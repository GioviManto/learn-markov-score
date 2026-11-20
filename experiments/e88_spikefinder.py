#!/usr/bin/env python
"""E88 — real calcium imaging (Spikefinder): the calcium kernel learned by EM from fluorescence alone.

Fluorescence is a noisy view of the calcium concentration, F = c + sigma z. After scaling by a0 = (1 + sigma^2)^(-1/2) it is
the calcium chain at the diffusion time t0 = log(1 + sigma^2)/2: a0 F = a0 c + sqrt(1 - a0^2) z. So EM through grid BP learns
the kernel K(c'|c) from the fluorescence (one noisy view per window, each at its neuron's t0), and BP then gives

    the score of the diffused fluorescence y = alpha_s F + sqrt(Delta_s) xi at every level: BP on c with emission variance
    alpha_s^2 sigma^2 + Delta_s, so xi_hat = sqrt(Delta_s) (y - alpha_s E[c|y]) / (alpha_s^2 sigma^2 + Delta_s);
    the held-out likelihood of the scaled fluorescence;
    the posterior of c on whole traces, hence spike inference: r_k = (E[c_k|F] - E[c_(k-1)|F])_+.

Networks are trained by DSM on the fluorescence windows themselves (the clean data of a diffusion model of fluorescence)
and scored by the same held-out DSM loss. No exact score exists on real data; E87 showed the DSM loss ranks models like the
score error.

Parts
-----
check      G1 (data), G2 (sigma estimate on E84's synthetic chains) -> check.csv
kernels    datasets x seeds x sizes x (gauss, mixture, energy) -> kernels.csv  (dsm per level, nll, spike correlations)
nets       datasets x seeds x sizes x (window, bigru) -> nets.csv  (dsm per level)
baselines  datasets x seeds -> baselines.csv  (spike correlations of raw differencing and OASIS)

PREDECLARED in experiments/registry/E88.json (G1-G3, P1-P5, D1-D4) before this file was written. Data are NOT in git:
MSD_SPIKEFINDER_DIR (or --set data_dir=...) points at the extracted spikefinder.train/ folder.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e03_baselines as e03  # noqa: E402
import e56_kernel_families as e56  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score.bp_grid import grid_bp_batch, make_grid  # noqa: E402
from markov_score.em import fit_em  # noqa: E402
from markov_score.kernels import GaussianAR1Kernel, MixtureInnovationKernel  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

T_SCHEDULE = e03.T_SCHEDULE
D_SITES = 32
DEFAULT_DIR = os.environ.get("MSD_SPIKEFINDER_DIR", str(Path.home() / "msd-icml" / "data" / "spikefinder" / "train" / "spikefinder.train"))
NET_HP = {"window": ({"radius": 4, "width": 64}, 1e-3), "bigru": ({"hidden": 32}, 1e-3)}
NET_LADDER = (250, 500, 1000, 2000, 4000, 8000, 16000, 32000)

SETTINGS = dict(data_dir=DEFAULT_DIR, datasets=tuple(range(1, 11)), seeds=(0, 1), sizes=(2048, 256), test_frac=0.3,
                n_val=512, n_test=2048, half_width=14.0, grid_size=561, block=4, base_win=750, base_q=10.0,
                sigma_clip=(0.05, 0.95), arms=("energy", "mixture", "gauss"), nets=("bigru", "window"),
                components=8, mix_ladder=(10, 20, 40, 80, 160, 300, 600, 900, 1200), energy_hidden=16,
                energy_ladder=e56.LADDER, energy_lr=e56.SETTINGS["energy_lr"], energy_inner=e56.SETTINGS["energy_inner"],
                gauss_ladder=(10, 20, 40, 80, 160, 300), net_ladder=NET_LADDER, batch_size=64, grad_clip=1.0,
                torch_threads=1, device="cpu", em_init_rho=0.9, em_init_var=0.19, g2_traces=64, g2_len=3000, g2_sigma=0.3)
QUICK = dict(datasets=(4, 5), seeds=(0,), sizes=(64,), n_val=48, n_test=64, grid_size=141, mix_ladder=(2, 4),
             energy_ladder=(2, 4), gauss_ladder=(2, 4), net_ladder=(20, 40), batch_size=16, energy_hidden=8, g2_traces=4,
             g2_len=800)


# ----------------------------------------------------------------------------------------------- data

def rolling_percentile(x: np.ndarray, win: int, q: float) -> np.ndarray:
    """Centred rolling q-th percentile, window `win` (shrinking at the ends)."""
    h = win // 2
    out = np.empty_like(x)
    step = max(1, win // 50)                       # evaluate on a stride and interpolate: the baseline is slow
    idx = np.arange(0, len(x), step)
    vals = np.array([np.percentile(x[max(0, i - h):i + h + 1], q) for i in idx])
    out[:] = np.interp(np.arange(len(x)), idx, vals)
    return out


def noise_sd_psd(x: np.ndarray, fs: float = 25.0) -> float:
    """The registered estimator, kept for the record: sigma^2 = mean Welch density over [fs/4, fs/2] times fs/2.
    It FAILED G2 (the chain's own white innovations add power at high frequencies); see the E88 amendment."""
    from scipy.signal import welch
    f, p = welch(x, fs=fs, nperseg=min(256, len(x)))
    band = (f >= fs / 4) & (f <= fs / 2)
    return float(np.sqrt(np.mean(p[band]) * fs / 2))


def noise_sd(x: np.ndarray) -> float:
    """Amended estimator (20 Nov, before any real-data run): F = c + sigma z with c of geometric autocovariance
    V g^k (any chain c' = g c + innovations, spikes included) gives C0 = V + sigma^2, C1 = V g, C2 = V g^2, so
    sigma^2 = C0 - C1^2 / C2."""
    x = x - x.mean()
    c0, c1, c2 = (float(np.mean(x[k:] * x[: len(x) - k])) for k in (0, 1, 2))
    if c2 <= 0:
        return float("nan")
    return float(np.sqrt(max(c0 - c1 * c1 / c2, 0.0)))


def preprocess(F100: np.ndarray, S100: np.ndarray, cfg) -> dict:
    """100 Hz raw trace -> 25 Hz standardised fluorescence, spike counts per 40 ms, and its noise sd."""
    b = int(cfg["block"])
    T = (len(F100) // b) * b
    F = F100[:T].reshape(-1, b).mean(1)
    S = S100[:T].reshape(-1, b).sum(1)
    F = F - rolling_percentile(F, int(cfg["base_win"]), float(cfg["base_q"]))
    F = F / F.std()
    lo, hi = cfg["sigma_clip"]
    sd = noise_sd(F)
    return {"F": F, "S": S, "sigma": float(np.clip(sd if np.isfinite(sd) else hi, lo, hi))}


def load_dataset(cfg, k: int) -> list[dict]:
    import pandas as pd
    d = Path(cfg["data_dir"])
    C = pd.read_csv(d / f"{k}.train.calcium.csv")
    S = pd.read_csv(d / f"{k}.train.spikes.csv")
    neurons = []
    for j, col in enumerate(C.columns):
        f = C[col].to_numpy(float); s = S[S.columns[j]].to_numpy(float)
        ok = ~np.isnan(f) & ~np.isnan(s)
        last = np.nonzero(ok)[0].max() + 1
        f, s = f[:last], s[:last]
        if np.isnan(f).any() or np.isnan(s).any():     # interior gaps: keep the longest clean prefix
            bad = np.nonzero(np.isnan(f) | np.isnan(s))[0][0]
            f, s = f[:bad], s[:bad]
        neurons.append({"neuron": j, **preprocess(f, s, cfg)})
    return neurons


def windows(F: np.ndarray, d: int = D_SITES) -> np.ndarray:
    m = len(F) // d
    return F[: m * d].reshape(m, d)


def clip_level(cfg) -> float:
    """Amendment 2 (20 Nov): every window and trace is clipped to the grid minus half a unit, for kernels and networks
    alike, so that no observation falls outside the grid BP integrates over."""
    return float(cfg["half_width"]) - 0.5


def split(cfg, k: int, seed: int, neurons: list[dict]) -> dict:
    """Test neurons, validation / training / test windows (each window carries its neuron's sigma)."""
    n_neu = len(neurons)
    perm = rng_for("e88-split", k, seed).permutation(n_neu)
    n_test = max(1, int(np.ceil(cfg["test_frac"] * n_neu)))
    test_ids, train_ids = sorted(perm[:n_test].tolist()), sorted(perm[n_test:].tolist())

    c = clip_level(cfg)

    def pool(ids):
        W = [np.clip(windows(neurons[i]["F"]), -c, c) for i in ids]
        sig = [np.full(len(w), neurons[i]["sigma"]) for i, w in zip(ids, W)]
        return np.concatenate(W), np.concatenate(sig)

    Wtr, Str = pool(train_ids)
    Wte, Ste = pool(test_ids)
    pv = rng_for("e88-val", k, seed).permutation(len(Wtr))
    n_val = min(int(cfg["n_val"]), len(Wtr) // 4)
    val, rest = pv[:n_val], pv[n_val:]
    pt = rng_for("e88-test", k, seed).permutation(len(Wte))[: int(cfg["n_test"])]
    return {"test_ids": test_ids, "train_ids": train_ids, "val": (Wtr[val], Str[val]), "rest": (Wtr[rest], Str[rest]),
            "test": (Wte[pt], Ste[pt])}


def train_set(cfg, k, seed, n, sp):
    W, S = sp["rest"]
    idx = rng_for("e88-train", k, seed, n).permutation(len(W))[: int(n)]
    return W[idx], S[idx]


def noises(tag, k, seed, shape):
    rng = rng_for(tag, k, seed)
    return {t: rng.standard_normal(shape) for t in T_SCHEDULE}


# ------------------------------------------------------------------------------------------- scoring

def _groups_by_sigma(S):
    for s in np.unique(S):
        yield s, np.nonzero(S == s)[0]


def kernel_dsm(log_k, grid, w, W, S, xi) -> dict[float, float]:
    """Mean (xi - xi_hat)^2 per level for a kernel: BP on c with emission variance alpha^2 sigma^2 + Delta."""
    out = {}
    for t in T_SCHEDULE:
        al, de = alpha_delta(t)
        Y = al * W + np.sqrt(de) * xi[t]
        tot = 0.0
        for s, ix in _groups_by_sigma(S):
            v = al * al * s * s + de
            m, _ = grid_bp_batch(grid, w, log_k, Y[ix], al, v)
            xh = np.sqrt(de) * (Y[ix] - al * m) / v
            tot += float(((xi[t][ix] - xh) ** 2).sum())
        out[t] = tot / W.size
    return out


def kernel_nll(log_k, grid, w, W, S) -> float:
    """Negative log-likelihood per site of the scaled fluorescence a0 F at t0 (one t0 per neuron)."""
    tot = 0.0
    for s, ix in _groups_by_sigma(S):
        a0 = 1.0 / np.sqrt(1.0 + s * s)
        _, _, ev = grid_bp_batch(grid, w, log_k, a0 * W[ix], a0, 1.0 - a0 * a0, return_evidence=True)
        tot -= float(np.sum(ev))
    return tot / W.size


def em_groups(W, S):
    out = []
    for s, ix in _groups_by_sigma(S):
        a0 = 1.0 / np.sqrt(1.0 + s * s)
        out.append((a0 * W[ix], a0, 1.0 - a0 * a0))
    return out


def posterior_c(log_k, grid, w, F, sigma) -> np.ndarray:
    a0 = 1.0 / np.sqrt(1.0 + sigma * sigma)
    m, _ = grid_bp_batch(grid, w, log_k, (a0 * F)[None, :], a0, 1.0 - a0 * a0, chunk=None)
    return np.asarray(m)[0]


def spike_corr(r: np.ndarray, s: np.ndarray) -> float:
    if np.std(r) == 0 or np.std(s) == 0:
        return float("nan")
    return float(np.corrcoef(r, s)[0, 1])


def oasis_ar1(y: np.ndarray, g: float) -> np.ndarray:
    """Nonnegative deconvolution, one exponential decay, no sparsity penalty (OASIS, Friedrich et al. 2017, Alg. 1).

    min 1/2 ||y - c||^2 subject to s_k = c_k - g c_(k-1) >= 0; returns s."""
    v, wt, st, ln = [], [], [], []
    for k, yk in enumerate(y):
        v.append(float(yk)); wt.append(1.0); st.append(k); ln.append(1)
        while len(v) > 1 and v[-2] * g ** ln[-2] > v[-1]:
            gl = g ** ln[-2]
            nv = (wt[-2] * v[-2] + gl * wt[-1] * v[-1]) / (wt[-2] + gl * gl * wt[-1])
            nw = wt[-2] + gl * gl * wt[-1]
            nl = ln[-2] + ln[-1]
            v[-2:], wt[-2:], ln[-2:], st[-2:] = [nv], [nw], [nl], [st[-2]]
    c = np.empty(len(y))
    for vi, si, li in zip(v, st, ln):
        c[si:si + li] = max(vi, 0.0) * g ** np.arange(li)
    s = np.diff(c, prepend=0.0)
    s[1:] = c[1:] - g * c[:-1]
    return np.maximum(s, 0.0)


def oasis_decay(F: np.ndarray, sigma: float) -> float:
    x = F - F.mean()
    var = float(np.mean(x * x))
    acov = float(np.mean(x[1:] * x[:-1]))
    return float(np.clip(acov / max(var - sigma * sigma, 1e-6), 0.5, 0.995))


# ------------------------------------------------------------------------------------------- cells

def _kernel0(cfg, arm, k, seed, n):
    rho, var = cfg["em_init_rho"], cfg["em_init_var"]
    if arm == "gauss":
        return GaussianAR1Kernel(rho=rho, q=var)
    if arm == "mixture":
        return MixtureInnovationKernel.init(int(cfg["components"]), rho=rho, var=var, rng=rng_for("e88-mix-init", k, seed, n))
    if arm == "energy":
        from markov_score.energy_kernel import NeuralEnergyKernel
        s = int(rng_for("e88-energy-init", k, seed, n).integers(0, 2**31 - 1))
        return NeuralEnergyKernel.init(hidden=int(cfg["energy_hidden"]), seed=s, half_width=cfg["half_width"],
                                       lr=cfg["energy_lr"], n_inner=cfg["energy_inner"], device=cfg["device"],
                                       fresh_on_reject=True)
    raise ValueError(arm)


def _ladder(cfg, arm):
    return tuple(int(c) for c in cfg[{"gauss": "gauss_ladder", "mixture": "mix_ladder", "energy": "energy_ladder"}[arm]])


def _kernel_cell(args):
    """Amendment 2: a cell whose BP loses all mass is a FAILED row (counted against every prediction); a checkpoint whose
    validation BP loses mass cannot be selected."""
    cfg, k, seed, n, arm = args
    try:
        return _kernel_cell_body(args)
    except FloatingPointError as e:
        return [dict(dataset=k, seed=seed, n_req=n, arm=arm, metric="failed", level=-1, neuron=-1, value=np.nan,
                     failed=1, error=str(e))]


def _kernel_cell_body(args):
    cfg, k, seed, n, arm = args
    t0 = time.time()
    neurons = load_dataset(cfg, k)
    sp = split(cfg, k, seed, neurons)
    W, S = train_set(cfg, k, seed, n, sp)
    grid, w = make_grid(cfg["half_width"], int(cfg["grid_size"]))
    clip = clip_level(cfg)
    Wc = W
    ck = _ladder(cfg, arm)
    _, trace, saved = fit_em(_kernel0(cfg, arm, k, seed, n), grid, w, em_groups(Wc, S), n_iters=max(ck),
                             tol=1e-12, checkpoints=set(ck))
    Wv, Sv = sp["val"]
    xi_v = noises("e88-val-noise", k, seed, Wv.shape)
    curve, best, best_v = {}, None, np.inf
    for it in sorted(saved):
        try:
            v = float(np.mean(list(kernel_dsm(saved[it].log_transition_matrix(grid), grid, w, Wv, Sv, xi_v).values())))
        except FloatingPointError:
            v = np.inf
        curve[it] = v
        if v < best_v:
            best, best_v = it, v
    if best is None:
        raise FloatingPointError("every checkpoint lost mass on the validation windows")
    kb = saved[best]
    log_k = kb.log_transition_matrix(grid)
    Wt, St = sp["test"]
    xi_t = noises("e88-test-noise", k, seed, Wt.shape)
    per = kernel_dsm(log_k, grid, w, Wt, St, xi_t)
    nll = kernel_nll(log_k, grid, w, Wt, St)
    base = dict(dataset=k, seed=seed, n_req=n, n_train=len(W), arm=arm, checkpoint=best, at_cap=int(best == max(saved)),
                n_params=int(len(np.asarray(kb.theta))), wall=time.time() - t0, sigma_med=float(np.median(S)),
                clipped=float(np.mean(np.abs(W) >= clip)), failed=0, val_curve=";".join(f"{a}:{b:.6f}" for a, b in sorted(curve.items())),
                theta=";".join(f"{x:.10g}" for x in np.asarray(kb.theta, float).ravel()),
                ll_monotone_drop=float(max(0.0, -np.min(np.diff(trace.log_evidence))) if len(trace.log_evidence) > 1 else 0.0))
    rows = [{**base, "metric": "dsm", "level": t, "neuron": -1, "value": v} for t, v in per.items()]
    rows.append({**base, "metric": "dsm", "level": -1, "neuron": -1, "value": float(np.mean(list(per.values())))})
    rows.append({**base, "metric": "nll", "level": -1, "neuron": -1, "value": nll})
    for i in sp["test_ids"]:
        nu = neurons[i]
        try:
            m = posterior_c(log_k, grid, w, np.clip(nu["F"], -clip, clip), nu["sigma"])
        except FloatingPointError:
            rows.append({**base, "metric": "spike_corr", "level": -1, "neuron": i, "value": np.nan, "failed": 1})
            continue
        r = np.maximum(np.diff(m, prepend=m[0]), 0.0)
        rows.append({**base, "metric": "spike_corr", "level": -1, "neuron": i, "value": spike_corr(r, nu["S"])})
    return rows


def _net_cell(args):
    import torch
    from markov_score import nn_torch as nt
    cfg, k, seed, n, arch = args
    torch.set_num_threads(int(cfg["torch_threads"]))
    t0 = time.time()
    neurons = load_dataset(cfg, k)
    sp = split(cfg, k, seed, neurons)
    W, _ = train_set(cfg, k, seed, n, sp)
    hp, lr = NET_HP[arch]
    model = nt.build(arch, D_SITES, **hp)
    ck = tuple(int(c) for c in cfg["net_ladder"])
    tcfg = nt.TrainConfig(steps=max(ck), batch_size=int(cfg["batch_size"]), lr=lr, grad_clip=cfg["grad_clip"],
                          parameterization="eps", loss="dsm", checkpoints=ck, t_levels=T_SCHEDULE, device=cfg["device"],
                          seed=int(rng_for("e88-net-seed", k, seed, n, arch).integers(0, 2**31 - 1)))
    saved = nt.train(model, W, tcfg)

    def dsm(den, Wx, xi):
        out = {}
        for t in T_SCHEDULE:
            al, de = alpha_delta(t)
            Y = al * Wx + np.sqrt(de) * xi[t]
            xh = (Y - al * den.posterior_mean(Y, t)) / np.sqrt(de)
            out[t] = float(((xi[t] - xh) ** 2).mean())
        return out

    Wv, _ = sp["val"]; xi_v = noises("e88-val-noise", k, seed, Wv.shape)
    curve, best, best_v = {}, None, np.inf
    for step in sorted(saved):
        v = float(np.mean(list(dsm(nt.Denoiser(nt.load_checkpoint(model, saved[step]), "eps"), Wv, xi_v).values())))
        curve[step] = v
        if v < best_v:
            best, best_v = step, v
    den = nt.Denoiser(nt.load_checkpoint(model, saved[best]), "eps")
    Wt, St = sp["test"]; xi_t = noises("e88-test-noise", k, seed, Wt.shape)
    per = dsm(den, Wt, xi_t)
    base = dict(dataset=k, seed=seed, n_req=n, n_train=len(W), arm=arch, checkpoint=best, at_cap=int(best == max(saved)),
                n_params=int(sum(p.numel() for p in model.parameters())), wall=time.time() - t0, sigma_med=float(np.median(St)),
                val_curve=";".join(f"{a}:{b:.6f}" for a, b in sorted(curve.items())))
    rows = [{**base, "metric": "dsm", "level": t, "neuron": -1, "value": v} for t, v in per.items()]
    rows.append({**base, "metric": "dsm", "level": -1, "neuron": -1, "value": float(np.mean(list(per.values())))})
    return rows


def _baseline_cell(args):
    cfg, k, seed = args
    neurons = load_dataset(cfg, k)
    sp = split(cfg, k, seed, neurons)
    rows = []
    for i in sp["test_ids"]:
        nu = neurons[i]
        F = np.clip(nu["F"], -clip_level(cfg), clip_level(cfg))
        raw = np.maximum(np.diff(F, prepend=F[0]), 0.0)
        g = oasis_decay(F, nu["sigma"])
        s_oasis = oasis_ar1(F, g)
        base = dict(dataset=k, seed=seed, neuron=i, sigma=nu["sigma"], length=len(nu["F"]), oasis_decay=g)
        rows.append({**base, "arm": "raw", "value": spike_corr(raw, nu["S"])})
        rows.append({**base, "arm": "oasis", "value": spike_corr(s_oasis, nu["S"])})
    return rows


# ------------------------------------------------------------------------------------------- parts

def part_check(cfg, out, workers=1):
    import hashlib
    from markov_score.calcium import CalciumChain
    rows = []
    zp = Path(cfg["data_dir"]).parent.parent / "spikefinder.train.zip"
    sha = hashlib.sha256(zp.read_bytes()).hexdigest() if zp.is_file() else ""
    for k in cfg["datasets"]:
        neu = load_dataset(cfg, k)
        nwin = int(sum(len(n["F"]) // D_SITES for n in neu))
        rows.append(dict(gate="G1", dataset=k, n_neurons=len(neu), n_windows=nwin, zip_sha256=sha,
                         sigma_med=float(np.median([n["sigma"] for n in neu])),
                         ok=int(len(neu) >= 3 and nwin >= 300 and all(len(n["F"]) == len(n["S"]) for n in neu))))
    chain = CalciumChain(0.90, 0.05)
    rng = rng_for("e88-g2", 0)
    est, est_psd = [], []
    for _ in range(int(cfg["g2_traces"])):
        c = chain.sample(rng, int(cfg["g2_len"]))
        F = c + cfg["g2_sigma"] * rng.standard_normal(len(c))
        est.append(noise_sd(F))
        est_psd.append(noise_sd_psd(F))
    med = float(np.median(est))
    print(f"  G2: moment estimator {med:.3f}, registered periodogram estimator {np.median(est_psd):.3f}, truth {cfg['g2_sigma']}")
    rows.append(dict(gate="G2", dataset=0, n_neurons=0, n_windows=0, zip_sha256=sha, sigma_med=med,
                     ok=int(abs(med - cfg["g2_sigma"]) / cfg["g2_sigma"] <= 0.15)))
    write_csv(Path(out) / "check.csv", rows)
    for r in rows:
        print(r)


def part_kernels(cfg, out, workers):
    cells = [(cfg, k, s, n, a) for n in sorted(cfg["sizes"], reverse=True) for a in cfg["arms"]
             for k in cfg["datasets"] for s in cfg["seeds"]]
    write_csv(Path(out) / "kernels.csv", run_cells(cells, _kernel_cell, workers, out, "kernels.csv",
                                                   key=lambda c: f"d{c[1]}_s{c[2]}_n{c[3]}_{c[4]}"))


def part_nets(cfg, out, workers):
    cells = [(cfg, k, s, n, a) for n in sorted(cfg["sizes"], reverse=True) for a in cfg["nets"]
             for k in cfg["datasets"] for s in cfg["seeds"]]
    write_csv(Path(out) / "nets.csv", run_cells(cells, _net_cell, workers, out, "nets.csv",
                                                key=lambda c: f"d{c[1]}_s{c[2]}_n{c[3]}_{c[4]}"))


def part_baselines(cfg, out, workers):
    cells = [(cfg, k, s) for k in cfg["datasets"] for s in cfg["seeds"]]
    write_csv(Path(out) / "baselines.csv", run_cells(cells, _baseline_cell, workers, out, "baselines.csv",
                                                     key=lambda c: f"d{c[1]}_s{c[2]}"))


def main() -> None:
    parser = experiment_parser("e88_spikefinder", "Real calcium imaging: the calcium kernel by EM from fluorescence")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"check": ("G1 data, G2 sigma estimate", lambda c, o: part_check(c, o, w)),
             "kernels": ("kernels by EM from fluorescence", lambda c, o: part_kernels(c, o, w)),
             "nets": ("networks by DSM on fluorescence", lambda c, o: part_nets(c, o, w)),
             "baselines": ("raw differencing and OASIS", lambda c, o: part_baselines(c, o, w))}
    if args.list_parts:
        print("\n".join(parts)); return
    selected = select_parts(parts, args.only)
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected) if args.only else "all"
    resolved = {"quick": args.quick, "parts": list(selected), "overrides": args.set, **cfg}
    write_json(out / f"params_{tag}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(cfg, out)


if __name__ == "__main__":
    main()
