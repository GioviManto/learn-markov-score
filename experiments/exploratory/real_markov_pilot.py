"""EXPLORATORY (not registered, not frozen): U-Net vs transformer vs our kernel + BP on three real candidate chains.

Same protocol for every arm: windows of T frames cut from the training segments (stride 4, overlapping), n of them drawn
per seed; validation and test windows are non-overlapping, from held-out blocks (or held-out particles for the colloid);
the test noise draws are shared by all arms. There is no oracle on real data, so the metric is the DSM loss
(alpha^2 / Delta^2 x posterior-mean MSE per entry, averaged over the twelve levels), reported as a ratio to the
linear-Gaussian reference (lmmse: the best linear denoiser from the training windows' covariance). Below 1 beats it.

Arms
  lmmse       the linear reference (exact for a Gaussian process)
  unet        DDPM-style 1-D U-Net over time, eps-prediction, Adam + EMA, checkpoint chosen on the validation DSM
  tfm         transformer over the T frame tokens, same recipe
  ours        first-order neural energy kernel on a grid, clean maximum likelihood, exact BP
  ours_noise  a HIDDEN first-order chain seen through white noise of learned sd sigma: kernel and sigma fitted by the exact
              marginal likelihood (forward algorithm on the grid); the denoiser is BP on the hidden chain with emission
              variance alpha^2 sigma^2 + Delta, then E[y | x] = E[a | x] + alpha sigma^2 (x - alpha E[a | x]) / (alpha^2 sigma^2 + Delta)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import real_markov_data as rmd
import torch
import torch.nn.functional as F
from torch import nn
from video_latent_pilot import S_LEVELS, Transformer, UNet, n_params

torch.set_num_threads(4)


# ------------------------------------------------------------------ windows
def windows(segs, T: int, stride: int) -> np.ndarray:
    out = [s[i:i + T] for s in segs for i in range(0, len(s) - T + 1, stride)]
    return np.stack(out).astype(np.float32) if out else np.zeros((0, T, segs[0].shape[1]), np.float32)


def noisy_sets(W: np.ndarray, reps: int, seed: int):
    rng = np.random.default_rng(seed)
    out = []
    for s in S_LEVELS:
        a, d = math.exp(-s), 1.0 - math.exp(-2 * s)
        A = np.repeat(W, reps, 0)
        out.append((s, A, (a * A + math.sqrt(d) * rng.standard_normal(A.shape)).astype(np.float32)))
    return out


def dsm(fn, sets) -> np.ndarray:
    v = []
    for s, A, X in sets:
        a, d = math.exp(-s), 1.0 - math.exp(-2 * s)
        v.append(a * a / (d * d) * float(((fn(X, s) - A) ** 2).mean()))
    return np.array(v)


# ------------------------------------------------------------------ grid and BP (any state dimension D)
def make_grid(train_segs, G: int, margin: float = 0.5):
    allv = np.concatenate(train_segs)
    axes = [np.linspace(allv[:, j].min() - margin, allv[:, j].max() + margin, G) for j in range(allv.shape[1])]
    U = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, allv.shape[1])
    return U, axes


def bp_mean(x, s, U, logK, log_pi, sigma2: float = 0.0):
    """Posterior mean of the RECORDED clip y given x = alpha y + sqrt(Delta) xi, for a hidden chain a (kernel K, initial
    law pi) with y = a + sigma eta. sigma2 = 0 is the clean case."""
    a, d = math.exp(-s), 1.0 - math.exp(-2 * s)
    v = a * a * sigma2 + d
    X = torch.as_tensor(x, dtype=torch.float32)
    Ut = torch.as_tensor(U, dtype=torch.float32)
    K = torch.as_tensor(logK, dtype=torch.float32).exp()
    pi = torch.as_tensor(log_pi, dtype=torch.float32).exp()
    out = []
    for i in range(0, len(X), 512):
        Xb = X[i:i + 512]
        logE = -((Xb[:, :, None, :] - a * Ut[None, None]) ** 2).sum(-1) / (2 * v)
        E = torch.exp(logE - logE.amax(-1, keepdim=True))
        B, T, M = E.shape
        fwd = torch.empty_like(E)
        f = pi[None] * E[:, 0]
        f = f / f.sum(-1, keepdim=True)
        fwd[:, 0] = f
        for t in range(1, T):
            f = (f @ K) * E[:, t]
            f = f / f.sum(-1, keepdim=True)
            fwd[:, t] = f
        bk = torch.ones_like(E[:, 0])
        post = torch.empty_like(E)
        post[:, -1] = fwd[:, -1]
        for t in range(T - 2, -1, -1):
            bk = (E[:, t + 1] * bk) @ K.T
            bk = bk / bk.sum(-1, keepdim=True)
            post[:, t] = fwd[:, t] * bk
        post = post / post.sum(-1, keepdim=True)
        ma = post @ Ut
        out.append((ma + a * sigma2 * (Xb - a * ma) / v).numpy())
    return np.concatenate(out)


class EnergyKernel(nn.Module):
    def __init__(self, U, hidden=64):
        super().__init__()
        self.register_buffer("U", torch.as_tensor(U, dtype=torch.float32))
        D = self.U.shape[1]
        self.net = nn.Sequential(nn.Linear(3 * D, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def energy(self, z, zp):
        m, k, D = len(z), len(zp), z.shape[1]
        zz, pp = z[:, None].expand(m, k, D), zp[None].expand(m, k, D)
        return self.net(torch.cat([zz, pp, pp - zz], -1)).squeeze(-1)

    def log_matrix(self):                                    # log K[j, k] on the grid, rows normalised
        rows = []
        for i in range(0, len(self.U), 512):
            e = self.energy(self.U[i:i + 512], self.U)
            rows.append(e - torch.logsumexp(e, 1, keepdim=True))
        return torch.cat(rows)


def empirical_log_pi(train_segs, U, axes):
    """Initial law: the training marginal soft-binned onto the grid with a Gaussian of one grid step."""
    allv = torch.as_tensor(np.concatenate(train_segs)[::max(1, sum(len(s) for s in train_segs) // 20000)], dtype=torch.float32)
    h = torch.as_tensor([ax[1] - ax[0] for ax in axes], dtype=torch.float32)
    Ut = torch.as_tensor(U, dtype=torch.float32)
    lp = torch.logsumexp(-(((allv[:, None] - Ut[None]) / h) ** 2).sum(-1) / 2, 0)
    return (lp - torch.logsumexp(lp, 0)).numpy()


def fit_clean(A, U, seed, steps=1500, batch=256, lr=3e-3):
    torch.manual_seed(seed)
    ker = EnergyKernel(U)
    opt = torch.optim.Adam(ker.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    src = torch.as_tensor(A[:, :-1].reshape(-1, A.shape[2]))
    dst = torch.as_tensor(A[:, 1:].reshape(-1, A.shape[2]))
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        j = torch.randint(len(src), (batch,), generator=g)
        z, zp = src[j], dst[j]
        e_all = ker.energy(z, ker.U)
        e_obs = ker.net(torch.cat([z, zp, zp - z], -1)).squeeze(-1)
        loss = -(e_obs - torch.logsumexp(e_all, 1)).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    with torch.no_grad():
        return ker, ker.log_matrix().numpy(), 0.0


def fit_noise(A, U, seed, log_pi, steps=1500, batch=64, lr=3e-3):
    """Kernel + white-noise sd by the exact marginal likelihood of the recorded windows (forward algorithm on the grid)."""
    torch.manual_seed(seed)
    ker = EnergyKernel(U)
    log_s = nn.Parameter(torch.tensor(math.log(0.3)))
    opt = torch.optim.Adam(list(ker.parameters()) + [log_s], lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    At = torch.as_tensor(A)
    lpi = torch.as_tensor(log_pi, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        y = At[torch.randint(len(At), (batch,), generator=g)]            # (B, T, D)
        s2 = torch.exp(2 * log_s)
        logE = -((y[:, :, None, :] - ker.U[None, None]) ** 2).sum(-1) / (2 * s2) - 0.5 * y.shape[2] * torch.log(2 * math.pi * s2)
        logK = ker.log_matrix()
        lf = lpi[None] + logE[:, 0]
        for t in range(1, y.shape[1]):
            lf = torch.logsumexp(lf[:, :, None] + logK[None], 1) + logE[:, t]
        loss = -torch.logsumexp(lf, 1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    with torch.no_grad():
        return ker, ker.log_matrix().numpy(), float(torch.exp(2 * log_s))


# ------------------------------------------------------------------ networks with validation selection
def train_net(model, A, val_sets, dev, steps, seed, batch=64, lr=2e-4, every=500):
    model = model.to(dev)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ema = copy.deepcopy(model).eval()
    At = torch.as_tensor(A)
    lv = torch.as_tensor(S_LEVELS, dtype=torch.float32)
    best, best_v, curve = None, float("inf"), {}
    for it in range(steps):
        for gp in opt.param_groups:
            gp["lr"] = lr * min(1.0, (it + 1) / 200)
        a = At[torch.randint(len(At), (batch,), generator=g)]
        s = lv[torch.randint(len(lv), (batch,), generator=g)]
        al, de = torch.exp(-s)[:, None, None], (1 - torch.exp(-2 * s))[:, None, None]
        eps = torch.randn(a.shape, generator=g)
        x = al * a + de.sqrt() * eps
        loss = F.mse_loss(model(x.to(dev), s.to(dev)), eps.to(dev))
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        dcy = min(0.999, (1 + it) / (10 + it))
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(dcy).add_(pm, alpha=1 - dcy)
        if (it + 1) % every == 0 or it + 1 == steps:
            v = float(dsm(lambda X, s_: net_mean(ema, X, s_, dev), val_sets).mean())
            curve[it + 1] = v
            if v < best_v:
                best_v, best = v, copy.deepcopy(ema)
    return best, curve


@torch.no_grad()
def net_mean(model, X, s, dev, chunk=1024):
    a, d = math.exp(-s), 1.0 - math.exp(-2 * s)
    out = []
    for i in range(0, len(X), chunk):
        xb = torch.as_tensor(X[i:i + chunk]).to(dev)
        eps = model(xb, torch.full((len(xb),), s, dtype=torch.float32, device=dev))
        out.append(((xb - math.sqrt(d) * eps) / a).cpu().numpy())
    return np.concatenate(out)


def lmmse_fn(train_segs):
    """A FIXED yardstick (independent of n): the best linear denoiser of a stationary process whose mean and block-Toeplitz
    covariance are estimated from the whole training block, built for whatever clip length it is asked to score."""
    allv = np.concatenate(train_segs).astype(np.float64)
    mu0 = allv.mean(0)
    D = allv.shape[1]
    cache = {}

    def cov(T):
        if T not in cache:
            gam = []
            for k in range(T):
                num, cnt = np.zeros((D, D)), 0
                for s in train_segs:
                    s = s.astype(np.float64) - mu0
                    if len(s) > k:
                        num += s[: len(s) - k].T @ s[k:]
                        cnt += len(s) - k
                gam.append(num / cnt)
            C = np.zeros((T * D, T * D))
            for i in range(T):
                for j in range(T):
                    C[i * D:(i + 1) * D, j * D:(j + 1) * D] = gam[j - i] if j >= i else gam[i - j].T
            cache[T] = C
        return cache[T]

    def fn(X, s):
        a, d = math.exp(-s), 1.0 - math.exp(-2 * s)
        T = X.shape[1]
        C, mu = cov(T), np.tile(mu0, T)
        Xf = X.reshape(len(X), -1).astype(np.float64)
        Gm = a * C @ np.linalg.inv(a * a * C + d * np.eye(len(C)))
        return (mu + (Xf - a * mu) @ Gm.T).reshape(X.shape).astype(np.float32)
    return fn


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=["alanine", "hairpin", "colloid"])
    ap.add_argument("--n", type=int, nargs="+", default=[64, 512, 4096])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--T_long", type=int, default=48)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--kernel_steps", type=int, default=1500)
    ap.add_argument("--G", type=int, default=0)
    ap.add_argument("--n_test", type=int, default=512)
    ap.add_argument("--arms", nargs="+", default=["lmmse", "unet", "tfm", "ours", "ours_noise"])
    ap.add_argument("--stride_data", type=int, default=0)
    args = ap.parse_args()

    if args.data == "alanine":
        data = rmd.load_alanine(args.stride_data or 10)
    elif args.data == "hairpin":
        data = rmd.load_hairpin(args.stride_data or 4)
    else:
        data = rmd.load_colloid(args.stride_data or 1)
    D = data["meta"]["D"]
    G = args.G or (241 if D == 1 else 48)
    U, axes = make_grid(data["train"], G)
    log_pi = empirical_log_pi(data["train"], U, axes)
    pool = windows(data["train"], args.T, 4)
    Wv = windows(data["val"], args.T, args.T)[:256]
    rng_t = np.random.default_rng(99)
    tests = {}
    for T in (args.T, args.T_long):
        Wt = windows(data["test"], T, T)
        Wt = Wt[rng_t.permutation(len(Wt))[: max(64, args.n_test * args.T // T)]]
        tests[T] = noisy_sets(Wt, 4, 123 + T)
    val_sets = noisy_sets(Wv, 2, 7)
    print(f"{args.data}: D={D} grid {G}^{D}  pool {len(pool)} train windows, val {len(Wv)}, test "
          f"{ {T: len(v[0][1]) for T, v in tests.items()} }", flush=True)
    out = Path(f"real_{args.data}.json")
    rows = json.loads(out.read_text()) if out.exists() else []
    for seed in args.seeds:
        for n in args.n:
            if n > len(pool):
                continue
            A = pool[np.random.default_rng(seed).choice(len(pool), n, replace=False)]
            fns, info = {}, {}
            for arm in args.arms:
                t0 = time.time()
                if arm == "lmmse":
                    fns[arm], info[arm] = lmmse_fn(data["train"]), dict(params=args.T * D * D + D)
                elif arm in ("unet", "tfm"):
                    torch.manual_seed(seed)
                    dev = "mps" if arm == "unet" and torch.backends.mps.is_available() else "cpu"
                    m = UNet(ch=D) if arm == "unet" else Transformer(ch=D)
                    best, curve = train_net(m, A, val_sets, dev, args.steps, seed)
                    fns[arm] = lambda X, s, m=best, dev=dev: net_mean(m, X, s, dev)
                    info[arm] = dict(params=n_params(best), val_curve=curve)
                elif arm == "ours":
                    ker, logK, s2 = fit_clean(A, U, seed, args.kernel_steps)
                    fns[arm] = lambda X, s, lk=logK: bp_mean(X, s, U, lk, log_pi)
                    info[arm] = dict(params=n_params(ker))
                elif arm == "ours_noise":
                    ker, logK, s2 = fit_noise(A, U, seed, log_pi, args.kernel_steps)
                    fns[arm] = lambda X, s, lk=logK, s2=s2: bp_mean(X, s, U, lk, log_pi, s2)
                    info[arm] = dict(params=n_params(ker) + 1, sigma2=s2)
                info[arm]["train_s"] = round(time.time() - t0, 1)
            for T, sets in tests.items():
                ref = dsm(fns["lmmse"], sets) if "lmmse" in fns else None
                for arm, fn in fns.items():
                    d = dsm(fn, sets)
                    r = dict(data=args.data, seed=seed, n=n, T=T, arm=arm, dsm=float(d.mean()),
                             ratio_lmmse=float(d.mean() / ref.mean()) if ref is not None else None,
                             per_level=d.round(4).tolist(), **info[arm])
                    rows.append(r)
                    print(f"{args.data} seed {seed} n {n:5d} T={T:2d} {arm:10s} DSM {r['dsm']:9.4f}  /lmmse "
                          f"{r['ratio_lmmse']:.3f}  params {info[arm]['params']:7d}  {info[arm]['train_s']:6.0f}s"
                          + (f"  sigma2 {info[arm]['sigma2']:.3f}" if 'sigma2' in info[arm] else ""), flush=True)
            out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
