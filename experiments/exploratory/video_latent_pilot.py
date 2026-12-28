"""EXPLORATORY pilot (not registered, not frozen): a latent "video" that is a first-order Markov chain,
three denoisers on the same data.

Video as a latent chain. One frame is a 2-D latent state z_t (the position of a blob, as in a latent video model whose
encoder is trivial); a clip is z_1..z_T. The truth is a first-order chain on a G x G grid with a NON-Gaussian kernel,

    K(z' | z)  proportional to  exp( -(|z'_1 - m_1(z)| + |z'_2 - m_2(z)|) / b ),    m(z) = rho R(theta) z,

a stochastic spiral with Laplace jumps. States are grid points, so sampling is exact and BP with this very kernel is the
Bayes oracle. Noising is the project's OU channel on every entry: x = e^-s a + sqrt(1 - e^-2s) xi.

Arms (all see the same n clean clips and the same test set; all return a posterior mean of the clean clip):
  unet   a 1-D DDPM-style U-Net over time (2 channels), eps-prediction, standard DSM recipe
  tfm    a transformer over the T frame tokens (sinusoidal positions, so length can change), eps-prediction
  ours   a neural energy kernel E_theta(z, z') on the grid, trained by clean maximum likelihood; the denoiser is exact BP
         (forward-backward on G^2 states) through that learned kernel
  bayes  BP with the true kernel

Metric: the DSM loss of the induced score, which is alpha^2 / Delta^2 times the posterior-mean MSE, averaged over the
twelve levels, reported as a ratio to Bayes. A second test length (T_long) probes length extrapolation: train T = 16, test T = 48.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

torch.set_num_threads(8)
DEV = "cpu"
S_LEVELS = np.geomspace(3.0 / 60.0, 3.0, 12)  # t/T in [1/60, 1] with T = 3, the project's schedule shape


# ------------------------------------------------------------------ truth: a first-order chain on a 2-D grid
class GridChain2D:
    def __init__(self, G: int = 32, half: float = 3.2, b: float = 0.25, rho: float = 0.93, theta: float = 0.35):
        ax = np.linspace(-half, half, G)
        self.G, self.ax = G, ax
        U = np.stack(np.meshgrid(ax, ax, indexing="ij"), -1).reshape(-1, 2)  # (G*G, 2)
        self.U = U
        R = rho * np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
        m = U @ R.T
        logk = -(np.abs(U[None, :, :] - m[:, None, :]).sum(-1)) / b      # [j, k]: from j to k
        logk -= logk.max(1, keepdims=True)
        K = np.exp(logk)
        self.K = K / K.sum(1, keepdims=True)
        pi = np.ones(G * G) / (G * G)
        for _ in range(400):
            pi = pi @ self.K
        self.pi = pi / pi.sum()
        self.cum = np.cumsum(self.K, 1)

    def sample(self, n: int, T: int, rng: np.random.Generator) -> np.ndarray:
        idx = np.empty((n, T), dtype=np.int64)
        idx[:, 0] = rng.choice(len(self.pi), size=n, p=self.pi)
        u = rng.random((n, T))
        for t in range(1, T):
            idx[:, t] = np.minimum((self.cum[idx[:, t - 1]] < u[:, t, None]).sum(1), len(self.pi) - 1)
        return idx

    def coords(self, idx: np.ndarray) -> np.ndarray:
        return self.U[idx].astype(np.float32)                              # (n, T, 2)


# ------------------------------------------------------------------ BP on the grid (batched, scaled forward-backward)
def bp_posterior_mean(x: np.ndarray, s: float, U: np.ndarray, K: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """x: (B, T, 2) noisy at level s. Returns the posterior mean of the clean clip, (B, T, 2)."""
    a, d = math.exp(-s), 1.0 - math.exp(-2 * s)
    X = torch.as_tensor(x, dtype=torch.float64)
    Ut, Kt, pit = (torch.as_tensor(v, dtype=torch.float64) for v in (U, K, pi))
    B, T, _ = X.shape
    logE = -((X[:, :, None, :] - a * Ut[None, None]) ** 2).sum(-1) / (2 * d)       # (B, T, G2)
    E = torch.exp(logE - logE.amax(-1, keepdim=True))
    fwd = torch.empty_like(E)
    f = pit[None] * E[:, 0]
    f = f / f.sum(-1, keepdim=True)
    fwd[:, 0] = f
    for t in range(1, T):
        f = (f @ Kt) * E[:, t]
        f = f / f.sum(-1, keepdim=True)
        fwd[:, t] = f
    bwd = torch.empty_like(E)
    bk = torch.ones_like(E[:, 0])
    bwd[:, -1] = bk
    for t in range(T - 2, -1, -1):
        bk = (E[:, t + 1] * bk) @ Kt.T
        bk = bk / bk.sum(-1, keepdim=True)
        bwd[:, t] = bk
    post = fwd * bwd
    post = post / post.sum(-1, keepdim=True)
    return (post @ Ut).numpy()


# ------------------------------------------------------------------ the networks
def temb(s: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    f = torch.exp(-math.log(10000.0) * torch.arange(half, device=s.device) / half)
    ang = 1000.0 * s[:, None] * f[None]
    return torch.cat([ang.sin(), ang.cos()], 1)


class Res(nn.Module):
    def __init__(self, ci, co, ed, g=8):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(g, ci), nn.Conv1d(ci, co, 3, padding=1)
        self.e = nn.Linear(ed, co)
        self.n2, self.c2 = nn.GroupNorm(g, co), nn.Conv1d(co, co, 3, padding=1)
        self.sk = nn.Conv1d(ci, co, 1) if ci != co else nn.Identity()

    def forward(self, h, e):
        y = self.c1(F.silu(self.n1(h))) + self.e(F.silu(e))[:, :, None]
        return self.sk(h) + self.c2(F.silu(self.n2(y)))


class Attn(nn.Module):
    def __init__(self, c, g=8):
        super().__init__()
        self.n, self.qkv, self.o = nn.GroupNorm(g, c), nn.Conv1d(c, 3 * c, 1), nn.Conv1d(c, c, 1)

    def forward(self, h):
        q, k, v = self.qkv(self.n(h)).chunk(3, 1)
        a = torch.softmax(q.transpose(1, 2) @ k / math.sqrt(q.shape[1]), -1)
        return h + self.o((a @ v.transpose(1, 2)).transpose(1, 2))


class UNet(nn.Module):
    """DDPM-style 1-D U-Net over time: widths (c, 2c, 2c) at T, T/2, T/4, two residual blocks, attention at the coarsest level."""

    def __init__(self, c=32, ch=2):
        super().__init__()
        ed = 4 * c
        self.c = c
        self.emb = nn.Sequential(nn.Linear(c, ed), nn.SiLU(), nn.Linear(ed, ed))
        self.stem = nn.Conv1d(ch, c, 3, padding=1)
        self.d1 = nn.ModuleList([Res(c, c, ed), Res(c, c, ed)])
        self.down1 = nn.Conv1d(c, 2 * c, 3, stride=2, padding=1)
        self.d2 = nn.ModuleList([Res(2 * c, 2 * c, ed), Res(2 * c, 2 * c, ed)])
        self.down2 = nn.Conv1d(2 * c, 2 * c, 3, stride=2, padding=1)
        self.m1, self.ma, self.m2 = Res(2 * c, 2 * c, ed), Attn(2 * c), Res(2 * c, 2 * c, ed)
        self.u2 = nn.ModuleList([Res(4 * c, 2 * c, ed), Res(4 * c, 2 * c, ed)])
        self.up2 = nn.Conv1d(2 * c, 2 * c, 3, padding=1)
        self.u1 = nn.ModuleList([Res(2 * c, c, ed), Res(2 * c, c, ed)])
        self.up1 = nn.Conv1d(2 * c, c, 3, padding=1)
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv1d(c, ch, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight), nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, s):                                   # x: (B, T, 2)
        e = self.emb(temb(s, self.c))
        h = self.stem(x.transpose(1, 2))
        s1 = []
        for r in self.d1:
            h = r(h, e); s1.append(h)
        h = self.down1(h)
        s2 = []
        for r in self.d2:
            h = r(h, e); s2.append(h)
        h = self.down2(h)
        h = self.m2(self.ma(self.m1(h, e)), e)
        h = F.interpolate(h, scale_factor=2.0, mode="nearest")
        h = self.up2(h)
        for r in self.u2:
            h = r(torch.cat([h, s2.pop()], 1), e)
        h = F.interpolate(h, scale_factor=2.0, mode="nearest")
        h = self.up1(h)
        for r in self.u1:
            h = r(torch.cat([h, s1.pop()], 1), e)
        return self.out(h).transpose(1, 2)


class Transformer(nn.Module):
    """Pre-norm transformer over the T frame tokens; sinusoidal positions and the noise level added to every token."""

    def __init__(self, d=64, layers=4, heads=4, ch=2):
        super().__init__()
        self.d = d
        self.inp, self.out = nn.Linear(ch, d), nn.Linear(d, ch)
        self.tm = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        nn.init.zeros_(self.out.weight), nn.init.zeros_(self.out.bias)

    def forward(self, x, s):
        B, T, _ = x.shape
        pos = torch.arange(T, device=x.device, dtype=x.dtype)
        half = self.d // 2
        f = torch.exp(-math.log(10000.0) * torch.arange(half, device=x.device) / half)
        pe = torch.cat([(pos[:, None] * f).sin(), (pos[:, None] * f).cos()], 1)
        h = self.inp(x) + pe[None] + self.tm(temb(s, self.d))[:, None]
        return self.out(self.enc(h))


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def train_dsm(model, A: np.ndarray, steps: int, seed: int, batch: int = 64, lr: float = 2e-4):
    """Standard DSM: fresh level and noise each step, eps-prediction, Adam + warm-up + clipping + EMA (decay 0.999)."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ema = {k: v.clone() for k, v in model.state_dict().items()}
    At = torch.as_tensor(A)
    lv = torch.as_tensor(S_LEVELS, dtype=torch.float32)
    for it in range(steps):
        for gp in opt.param_groups:
            gp["lr"] = lr * min(1.0, (it + 1) / 200)
        a = At[torch.randint(len(At), (batch,), generator=g)]
        s = lv[torch.randint(len(lv), (batch,), generator=g)]
        al, de = torch.exp(-s)[:, None, None], (1 - torch.exp(-2 * s))[:, None, None]
        eps = torch.randn(a.shape, generator=g)
        loss = F.mse_loss(model(al * a + de.sqrt() * eps, s), eps)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        dcy = min(0.999, (1 + it) / (10 + it))
        with torch.no_grad():
            for k, v in model.state_dict().items():
                ema[k].mul_(dcy).add_(v, alpha=1 - dcy) if v.dtype.is_floating_point else ema[k].copy_(v)
    model.load_state_dict(ema)
    return model.eval()


@torch.no_grad()
def net_posterior_mean(model, x: np.ndarray, s: float, chunk=256) -> np.ndarray:
    a, d = math.exp(-s), 1.0 - math.exp(-2 * s)
    out = []
    for i in range(0, len(x), chunk):
        xb = torch.as_tensor(x[i:i + chunk])
        eps = model(xb, torch.full((len(xb),), s, dtype=torch.float32))
        out.append(((xb - math.sqrt(d) * eps) / a).numpy())
    return np.concatenate(out)


# ------------------------------------------------------------------ ours: neural energy kernel, clean ML, exact BP
class EnergyKernel(nn.Module):
    """log K(z'|z) = E(z, z') - logsumexp_{z'' on the grid} E(z, z''), E a small MLP on (z, z', z' - z)."""

    def __init__(self, U: np.ndarray, hidden=64):
        super().__init__()
        self.register_buffer("U", torch.as_tensor(U, dtype=torch.float32))
        self.net = nn.Sequential(nn.Linear(6, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def energy(self, z, zp):                                   # z: (m, 2), zp: (k, 2) -> (m, k)
        m, k = len(z), len(zp)
        zz, pp = z[:, None].expand(m, k, 2), zp[None].expand(m, k, 2)
        return self.net(torch.cat([zz, pp, pp - zz], -1)).squeeze(-1)

    def log_rows(self, src: torch.Tensor):                     # normalised log K(. | src) over the whole grid, (m, G2)
        e = self.energy(self.U[src], self.U)
        return e - torch.logsumexp(e, 1, keepdim=True)

    @torch.no_grad()
    def matrix(self):                                          # the full K[j, k], rows sum to one
        out = []
        for i in range(0, len(self.U), 256):
            out.append(self.log_rows(torch.arange(i, min(i + 256, len(self.U)))).exp())
        return torch.cat(out).double().numpy()


def fit_energy_kernel(idx: np.ndarray, U: np.ndarray, steps: int, seed: int, batch: int = 128, lr: float = 3e-3):
    torch.manual_seed(seed)
    ker = EnergyKernel(U)
    opt = torch.optim.Adam(ker.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    src_all, dst_all = torch.as_tensor(idx[:, :-1].ravel()), torch.as_tensor(idx[:, 1:].ravel())
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        j = torch.randint(len(src_all), (batch,), generator=g)
        lr_ = ker.log_rows(src_all[j])
        loss = -lr_.gather(1, dst_all[j][:, None]).mean()          # clean maximum likelihood
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    K = ker.matrix()
    pi = np.ones(len(U)) / len(U)
    for _ in range(400):
        pi = pi @ K
    return ker.eval(), K, pi / pi.sum()


# ------------------------------------------------------------------ evaluation
def dsm_per_level(post_fn, A: np.ndarray, rng: np.random.Generator):
    """DSM loss of the score induced by each posterior mean: alpha^2 / Delta^2 * MSE per level (summed over entries, mean over clips)."""
    out = []
    for s in S_LEVELS:
        a, d = math.exp(-s), 1.0 - math.exp(-2 * s)
        x = (a * A + math.sqrt(d) * rng.standard_normal(A.shape)).astype(np.float32)
        mse = ((post_fn(x, s) - A) ** 2).sum((1, 2)).mean()
        out.append(a * a / (d * d) * mse)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[256, 2048])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--T_long", type=int, default=48)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--kernel_steps", type=int, default=1500)
    ap.add_argument("--n_test", type=int, default=256)
    ap.add_argument("--G", type=int, default=32)
    ap.add_argument("--arms", nargs="+", default=["unet", "tfm", "ours"])
    ap.add_argument("--out", default="video_latent_pilot.json")
    args = ap.parse_args()

    chain = GridChain2D(G=args.G)
    rows = []
    for seed in args.seeds:
        rng = np.random.default_rng(1000 + seed)
        test = {T: chain.coords(chain.sample(args.n_test, T, np.random.default_rng(777 + T))) for T in (args.T, args.T_long)}
        bayes = {}
        for T, A in test.items():
            r = np.random.default_rng(5 + T)
            bayes[T] = dsm_per_level(lambda x, s: bp_posterior_mean(x, s, chain.U, chain.K, chain.pi), A, r)
        for n in args.n:
            idx = chain.sample(n, args.T, rng)
            A = chain.coords(idx)
            for arm in args.arms:
                t0 = time.time()
                if arm == "ours":
                    ker, K, pi = fit_energy_kernel(idx, chain.U, args.kernel_steps, seed)
                    fn, npar = (lambda x, s, K=K, pi=pi: bp_posterior_mean(x, s, chain.U, K, pi)), n_params(ker)
                else:
                    torch.manual_seed(seed)
                    model = UNet() if arm == "unet" else Transformer()
                    train_dsm(model, A, args.steps, seed)
                    fn, npar = (lambda x, s, m=model: net_posterior_mean(m, x, s)), n_params(model)
                sec = time.time() - t0
                for T, At in test.items():
                    d = dsm_per_level(fn, At, np.random.default_rng(5 + T))
                    rows.append(dict(seed=seed, n=n, arm=arm, T=T, params=npar, seconds=round(sec, 1),
                                     ratio=float(d.mean() / bayes[T].mean()), per_level=(d / bayes[T]).round(3).tolist()))
                    print(f"seed {seed} n {n:5d} {arm:5s} T={T:3d} params {npar:6d}  DSM/Bayes {rows[-1]['ratio']:.3f}  ({sec:.0f}s train)", flush=True)
    Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
