#!/usr/bin/env python
"""E109 — generation with the paper's models, and length transfer (32 -> 128), on every dataset of the paper.

For each (dataset, k, seed, n) cell, with the source experiment's data, split and seeds unchanged:

    kernel        the paper's neural kernel (laplace/field: E93's EM refit, theta kept; hairpin/calcium: the frozen theta
                  of E98/E96 via outputs/E109_inputs; alanine: E106's clean-ML refit), inside BP
    transformer   the paper's transformer, retrained by DSM on the same windows with t log-uniform in [0.005, 3] (E64)

and then
    dsm   test DSM of both at L = 32 (the source's own test windows and noise: the kernel row reproduces the paper, G1)
          and at L = 128 (both trained at d = 32)
    gen   E64's reverse sampler (400 geometric levels, t = 3 -> 0.005, posterior-mean readout, common sampler noise) at
          L = 32 and 128; arms kernel, kernel_chain (the kernel's chain sampled directly), transformer, and exact / oracle
          (synthetic) or heldout (real, L = 32); metrics against the reference R (exact draws, or real test windows)

Samples of seed 0 are kept (samples/), the selected transformers too (models/), and long sequences at each Figure 8
panel's length at the largest n (long/).

PREDECLARED in experiments/registry/E109.json (G1-G2, P1-P6, D1-D6) before this file was written.

    python experiments/e109_generation_paper.py --quick --output-dir outputs/E109_quick --workers 4
"""
from __future__ import annotations

import csv
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from frozen_config import FROZEN  # noqa: E402
from markov_score import ancestral as an  # noqa: E402
from markov_score import gen_metrics as gm  # noqa: E402
from markov_score.bp_grid import grid_bp_batch, make_grid  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
T_SCHEDULE = tuple(FROZEN.t_grid)
INPUTS = ROOT / "outputs" / "E109_inputs" / "kernels.csv"
DIM = {"laplace": 1, "field": 1, "hairpin": 1, "calcium": 1, "alanine": 2}
LADDER_E93 = (500, 1000, 2000, 4000, 8000, 16000, 32000)
LADDER_E88 = (250, 500, 1000, 2000, 4000, 8000, 16000, 32000)
LADDER_E106 = (1000, 2000, 4000, 8000, 16000, 32000)

SETTINGS = dict(
    datasets=("alanine", "laplace", "field", "calcium", "hairpin"),
    sizes={"laplace": (32, 2048), "field": (32, 2048), "hairpin": (16, 256), "calcium": (16, 512), "alanine": (16, 4096)},
    seeds={"laplace": tuple(range(8)), "field": tuple(range(8)), "hairpin": tuple(range(8)), "calcium": tuple(range(4)),
           "alanine": tuple(range(4))},
    calcium_sets=tuple(range(1, 11)), lengths=(32, 128),
    n_gen={1: (1024, 256), 2: (256, 64)}, gen_steps=400, t_min=0.005, t_max=3.0,
    n_image=64, n_image_long=16, image_seed=0, n_fig=8,
    fig_len={"laplace": 200, "field": 200, "hairpin": 500, "calcium": 750, "alanine": 200}, fig_calcium_set=7,
    tfm=dict(d=32, heads=4, layers=2), tfm_lr=3e-3, batch_size=64, grad_clip=1.0, torch_threads=1,
    ladders={"laplace": LADDER_E93, "field": LADDER_E93, "hairpin": LADDER_E88, "calcium": LADDER_E88,
             "alanine": LADDER_E106},
    acf_lags=16, n_proj=128, energy_max=1000, calcium_cap_long=512, hairpin_reps_long=8,
    # E93's run settings (outputs/hpc_E93_*_d32/params_run.json driver_params)
    e93=dict(half_width=FROZEN.half_width, grid_size=FROZEN.n_grid, n_val=256, n_test=512, energy_lr=0.01,
             energy_inner=10, clean_top=800, em_top=800, torch_threads=1, batch_size=64, grad_clip=1.0),
    hairpin_dir=os.environ.get("MSD_HAIRPIN_DIR", str(Path.home() / "msd-icml" / "data" / "pymbar-hairpin-20R55_4T")),
    spikefinder_dir=os.environ.get("MSD_SPIKEFINDER_DIR",
                                   str(Path.home() / "msd-icml" / "data" / "spikefinder" / "train" / "spikefinder.train")),
    e106_dir=os.environ.get("MSD_DATA_DIR", str(Path.home() / "msd-icml" / "data")),
    e106_overrides={})
QUICK = dict(
    sizes={"laplace": (32,), "field": (32,), "hairpin": (16,), "calcium": (16,), "alanine": (16,)},
    seeds={d: (0,) for d in DIM}, calcium_sets=(7,), n_gen={1: (32, 8), 2: (8, 4)}, gen_steps=8, n_image=4,
    n_image_long=2, n_fig=2, fig_len={"laplace": 40, "field": 40, "hairpin": 40, "calcium": 40, "alanine": 40},
    ladders={d: (10, 20) for d in DIM}, energy_max=64, n_proj=16,
    e93=dict(half_width=FROZEN.half_width, grid_size=101, n_val=32, n_test=32, energy_lr=0.01, energy_inner=10,
             clean_top=10, em_top=4, torch_threads=1, batch_size=64, grad_clip=1.0),
    e106_overrides=dict(n_val=16, n_test=16, n_test_long=8, rep_test=1, grid2=24, hidden=16, k_ladder=(20, 40)))


# ============================================================================================ metrics

def _channels(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, float)
    return X[:, :, None] if X.ndim == 2 else X


def _acf(X: np.ndarray, lags: int) -> np.ndarray:
    """Pooled autocorrelation of each channel at lags 1..lags (the sample's own mean and variance): (lags, ch)."""
    X = _channels(X)
    Z = X - X.mean(axis=(0, 1))
    v = (Z * Z).mean(axis=(0, 1))
    return np.stack([(Z[:, :-k] * Z[:, k:]).mean(axis=(0, 1)) / v for k in range(1, lags + 1)])


def _crossings(X: np.ndarray, level: np.ndarray) -> np.ndarray:
    """Per channel: fraction of links whose ends lie on opposite sides of `level`."""
    s = np.sign(_channels(X) - level)
    return (s[:, 1:] != s[:, :-1]).mean(axis=(0, 1))


def _energy(G: np.ndarray, R: np.ndarray, max_n: int, seed: int) -> float:
    """Energy distance in R^(L ch) by Gram matrices (memory max_n^2, not max_n^2 L)."""
    rng = np.random.default_rng(seed)
    G = G[rng.permutation(len(G))[:max_n]]
    R = R[rng.permutation(len(R))[:max_n]]

    def md(A, B):
        d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
        return float(np.sqrt(np.maximum(d2, 0.0)).mean())
    return 2.0 * md(G, R) - md(G, G) - md(R, R)


def gen_metrics(G: np.ndarray, R: np.ndarray, cfg, seed: int) -> dict:
    """The registered metrics of G against R (standardised units, vector states flattened)."""
    Gc, Rc = _channels(G), _channels(R)
    L = Gc.shape[1]
    w1 = float(np.mean([gm.wasserstein1_1d(Gc[..., c], Rc[..., c]) for c in range(Gc.shape[2])]))
    pairs = lambda X: np.concatenate([X[:, :-1], X[:, 1:]], axis=2).reshape(-1, 2 * X.shape[2])  # noqa: E731
    pair_sw2 = gm.sliced_wasserstein2(pairs(Gc), pairs(Rc), n_proj=int(cfg["n_proj"]), seed=seed)
    lags = min(int(cfg["acf_lags"]), L - 1)
    acf_g, acf_r = _acf(Gc, lags), _acf(Rc, lags)
    level = np.median(Rc, axis=(0, 1))
    cg, cr = _crossings(Gc, level), _crossings(Rc, level)
    Gf, Rf = Gc.reshape(len(Gc), -1), Rc.reshape(len(Rc), -1)
    return {"w1": w1, "pair_sw2": pair_sw2, "acf_err": float(np.max(np.abs(acf_g - acf_r))),
            "acf1_gen": float(acf_g[0].mean()), "acf1_ref": float(acf_r[0].mean()),
            "cross_err": float(np.mean(np.abs(cg - cr))), "cross_gen": float(cg.mean()), "cross_ref": float(cr.mean()),
            "sw2": gm.sliced_wasserstein2(Gf, Rf, n_proj=int(cfg["n_proj"]), seed=seed),
            "energy": _energy(Gf, Rf, int(cfg["energy_max"]), seed),
            "var_gen": float(Gc.var()), "var_ref": float(Rc.var()), "mean_gen": float(Gc.mean()),
            "mean_ref": float(Rc.mean()), "n_gen": len(Gc), "n_ref": len(Rc)}


# ============================================================================================ sampler

def generate(pm, shape, ladder, rng) -> np.ndarray:
    """E64's sampler (markov_score.ancestral.generate) for any array shape: x ~ N(0, I) at the top level, DDPM bridge
    steps with the posterior mean, posterior-mean readout at the lowest level."""
    lv = sorted((float(t) for t in ladder), reverse=True)
    x = rng.standard_normal(shape)
    for hi, lo in zip(lv[:-1], lv[1:]):
        x = an.bridge_step(x, pm(x, hi), hi, lo, rng)
    return pm(x, lv[-1])


def measured_pm(grid, w, log_k, S, log_mu):
    """Posterior mean of the measured window y = a + sigma z (sigma per row S) from x = alpha y + sqrt(Delta) xi: BP on
    the hidden chain a with emission variance v = alpha^2 sigma^2 + Delta (E88's kernel_dsm), then
    E[y | x] = (x - Delta (x - alpha m) / v) / alpha."""
    S = np.asarray(S, float)
    groups = [(s, np.flatnonzero(S == s)) for s in np.unique(S)]

    def pm(X, t):
        al, de = alpha_delta(t)
        out = np.empty_like(X)
        for s, ix in groups:
            v = al * al * s * s + de
            m = grid_bp_batch(grid, w, log_k, X[ix], al, v, log_mu=log_mu)[0]
            out[ix] = (X[ix] - de * (X[ix] - al * m) / v) / al
        return out
    return pm


def grid_pm(grid, w, log_k, log_mu):
    return lambda X, t: grid_bp_batch(grid, w, log_k, X, *alpha_delta(t), log_mu=log_mu)[0]


def stationary_log_density(kernel, grid, w):
    import e33_field_learning as e33
    return e33._stationary_mu(grid, w)(kernel)


def net_dsm(pm, W, xi) -> float:
    """Mean over the twelve levels of the per-entry DSM loss (E88/E98/E106's formula) for any posterior mean."""
    tot = []
    for t in T_SCHEDULE:
        al, de = alpha_delta(t)
        Y = al * W + math.sqrt(de) * xi[t]
        tot.append(float(((xi[t] - (Y - al * pm(Y, t)) / math.sqrt(de)) ** 2).mean()))
    return float(np.mean(tot))


# ============================================================================================ transformer

def train_transformer(cfg, ds, k, seed, n, A, val_score):
    """The paper's transformer by DSM on A with t log-uniform in [t_min, t_max] (E64's recipe); checkpoint with the
    lowest validation DSM `val_score(pm)` over the source's ladder. Returns (pm, state, info)."""
    import torch
    from markov_score import nn_torch as nt
    from markov_score import unet_ddpm as ud
    torch.set_num_threads(int(cfg["torch_threads"]))
    ch = DIM[ds]
    s = int(rng_for("e109-net-init", ds, k, seed, n).integers(0, 2**31 - 1))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(s)
        model = (nt.Transformer(**cfg["tfm"], ch=2, pos="rel") if ch == 2 else nt.build("transformer", 32, **cfg["tfm"]))
    rng = np.random.default_rng(int(rng_for("e109-net-train", ds, k, seed, n).integers(0, 2**31 - 1)))
    torch.manual_seed(s + 1)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["tfm_lr"]))
    ck = set(int(c) for c in cfg["ladders"][ds])
    lo, hi = math.log(cfg["t_min"]), math.log(cfg["t_max"])
    shape_t = (-1,) + (1,) * (A.ndim - 1)
    saved = {}
    model.train()
    t0 = time.time()
    for step in range(1, max(ck) + 1):
        idx = rng.integers(0, len(A), size=min(int(cfg["batch_size"]), len(A)))
        a = torch.as_tensor(A[idx], dtype=torch.float32)
        t = torch.as_tensor(np.exp(rng.uniform(lo, hi, size=len(idx))), dtype=torch.float32)
        al, de = torch.exp(-t).reshape(shape_t), (1.0 - torch.exp(-2.0 * t)).reshape(shape_t)
        z = torch.as_tensor(rng.standard_normal(a.shape), dtype=torch.float32)
        loss = ((model(al * a + torch.sqrt(de) * z, t) - z) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
        opt.step()
        if step in ck:
            saved[step] = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
    train_wall = time.time() - t0
    model.eval()
    pm = lambda X, t: ud.posterior_mean(model, X, t)  # noqa: E731
    curve, best, best_v = {}, None, np.inf
    for step in sorted(saved):
        model.load_state_dict(saved[step])
        v = float(val_score(pm))
        curve[step] = v
        if v < best_v:
            best, best_v = step, v
    model.load_state_dict(saved[best])
    info = dict(checkpoint=best, at_cap=int(best == max(ck)), n_params=int(sum(p.numel() for p in model.parameters())),
                val=best_v, train_wall=train_wall, val_curve=";".join(f"{a}:{b:.6f}" for a, b in sorted(curve.items())))
    return pm, saved[best], info


# ============================================================================================ datasets

_INPUTS: dict = {}


def frozen_kernel(ds, k, seed, n) -> dict:
    if not _INPUTS:
        csv.field_size_limit(sys.maxsize)
        with INPUTS.open(newline="") as fh:
            for r in csv.DictReader(fh):
                _INPUTS[(r["dataset"], int(r["k"]), int(r["seed"]), int(r["n"]))] = r
    return _INPUTS[(ds, int(k), int(seed), int(n))]


def setup_synthetic(cfg, ds, k, seed, n) -> dict:
    """laplace / field at d = 32 exactly as E93 (make_data, arm_kernel_em's EM and selection), theta kept."""
    import e14_regime_baselines as e14
    import e55_unet_energy as e55
    import e93_alpha_scaling as e93
    from markov_score.em import fit_em
    from markov_score.priors import LaplaceAR1
    c93 = dict(cfg["e93"])
    data = e93.make_data(c93, ds, 32, seed, n)
    grid, w = data["grid"], data["w"]
    t0 = time.time()
    groups = [(X, *alpha_delta(t)) for X, t in e14._one_view_groups(data["A"], f"e93-em-{data['tag']}-M{n}", seed, 32)]
    ck = set(e93._ladder(c93["em_top"]))
    k0 = e93._energy_init(c93, data["tag"], seed, n, "em")
    _, trace, saved = fit_em(k0, grid, w, groups, n_iters=max(ck), tol=FROZEN.em_loglik_tol, checkpoints=ck,
                             log_mu=data["em_mu"])
    best, best_v = None, np.inf
    for it, kk in saved.items():                      # e93._pick's order and rule
        try:
            v = float(e93.excess_levels(e93._kernel_mean(data, kk), data["val"])[0].mean())
        except FloatingPointError:
            v = np.inf
        if v < best_v:
            best, best_v = it, v
    kern = saved[best]
    fit = dict(checkpoint=best, at_cap=int(best == max(saved)), n_params=int(np.asarray(kern.theta).size), val=best_v,
               fit_wall=time.time() - t0, note=f"iters={len(trace.log_evidence)};{trace.stop_reason}",
               theta=";".join(f"{x:.10g}" for x in np.asarray(kern.theta, float).ravel()))
    lk = kern.log_transition_matrix(grid)
    mu = stationary_log_density(kern, grid, w)
    if ds == "laplace":
        prior = LaplaceAR1(FROZEN.rho)
        lk_true, mu_true = prior.log_transition_matrix(grid), stationary_log_density(prior, grid, w)
        draw = lambda rng, m, L: np.stack([prior.sample(rng, L) for _ in range(m)])  # noqa: E731
    else:
        chain, _ = e55.resolve_cell(e55.find_cell(data["tag"]))
        lk_true, mu_true = chain.log_transition_matrix(grid), chain.log_stationary(grid)
        draw = lambda rng, m, L: chain.sample_batch(rng, m, L)  # noqa: E731
    cache = {}

    def bundle(L):
        if L not in cache:
            cache[L] = data if L == 32 else e93.make_data(c93, ds, L, seed, n)
        return cache[L]

    def score(pm, L):
        b = bundle(L)
        ex, bay = e93.excess_levels(pm, b["test"])
        return dict(dsm=float(ex.mean() + bay.mean()), excess=float(ex.mean()), bayes=float(bay.mean()))

    def kernel_score(L):
        return score(e93._kernel_mean(bundle(L), kern), L)

    return dict(
        A=data["A"], fit=fit, kernel_score=kernel_score, score=score,
        val_score=lambda pm: float(e93.excess_levels(pm, data["val"])[0].mean()),
        kernel_pm=lambda m: grid_pm(grid, w, lk, mu),
        kernel_chain=lambda rng, m, L: an.sample_grid_chain(lk, mu, grid, w, m, L, rng),
        reference=lambda L, m, rng: draw(rng, m, L), exact=lambda L, m, rng: draw(rng, m, L),
        oracle_pm=lambda m: grid_pm(grid, w, lk_true, mu_true), heldout=None,
        long_ref=lambda L, m: draw(rng_for("e109-long-ref", ds, seed, n), m, L), meta={})


def _hidden_chain(lk, mu, grid, w, S, rng, m, L):
    a = an.sample_grid_chain(lk, mu, grid, w, m, L, rng)
    return a + np.asarray(S, float)[:, None] * rng.standard_normal(a.shape), a


def setup_hairpin(cfg, ds, k, seed, n) -> dict:
    import e88_spikefinder as e88
    import e98_hairpin as e98
    from markov_score.energy_kernel import NeuralEnergyKernel
    c98 = dict(e98.SETTINGS, data_dir=cfg["hairpin_dir"])
    data = e98.load(c98)
    A = e98.train_set(c98, data, seed, n)
    r = frozen_kernel("hairpin", 0, seed, n)
    grid, w = make_grid(float(r["half_width"]), int(r["grid_size"]))
    kern = NeuralEnergyKernel.from_theta([float(x) for x in r["theta"].split(";")], int(r["hidden"]), float(r["half_width"]))
    lk = kern.log_transition_matrix(grid)
    mu = stationary_log_density(kern, grid, w)
    sigma = float(data["sigma"])
    fit = dict(checkpoint=int(r["checkpoint"]), at_cap=int(r["at_cap"]), n_params=int(r["n_params"]), val=np.nan,
               fit_wall=0.0, note=f"frozen {r['source']}", theta=r["theta"], frozen_dsm=float(r["frozen_dsm"]),
               sigma=sigma)

    def test_windows(L):
        z = data["test"]
        return z[: (len(z) // L) * L].reshape(-1, L)

    def bundle(L):
        if L == 32:
            return e98.scored(c98, data, "test", seed)                     # E98's own test windows and noise
        W = np.tile(test_windows(L), (int(cfg["hairpin_reps_long"]), 1))
        rng = rng_for("e109-hairpin-test", seed, L)
        return W, {t: rng.standard_normal(W.shape) for t in T_SCHEDULE}

    def kernel_score(L):
        W, xi = bundle(L)
        return dict(dsm=float(np.mean(list(e88.kernel_dsm(lk, grid, w, W, np.full(len(W), sigma), xi).values()))))

    Wv, xi_v = e98.scored(c98, data, "val", seed)
    return dict(
        A=A, fit=fit, kernel_score=kernel_score, score=lambda pm, L: dict(dsm=net_dsm(pm, *bundle(L))),
        val_score=lambda pm: net_dsm(pm, Wv, xi_v),
        kernel_pm=lambda m: measured_pm(grid, w, lk, np.full(m, sigma), mu),
        kernel_chain=lambda rng, m, L: _hidden_chain(lk, mu, grid, w, np.full(m, sigma), rng, m, L),
        reference=lambda L, m, rng: test_windows(L), exact=None, oracle_pm=None,
        heldout=lambda L: data["val"][: (len(data["val"]) // L) * L].reshape(-1, L),
        long_ref=lambda L, m: test_windows(L)[:m], meta=dict(mean_nm=data["mean_nm"], sd_nm=data["sd_nm"], sigma=sigma))


_CALCIUM: dict = {}


def setup_calcium(cfg, ds, k, seed, n) -> dict:
    import e88_spikefinder as e88
    import e96_spikefinder_arms as e96
    from markov_score.energy_kernel import NeuralEnergyKernel
    c96 = dict(e96.SETTINGS, data_dir=cfg["spikefinder_dir"])
    if k not in _CALCIUM:
        _CALCIUM.clear()
        _CALCIUM[k] = e88.load_dataset(c96, k)
    neurons = _CALCIUM[k]
    sp = e88.split(c96, k, seed, neurons)
    A, S_train = e88.train_set(c96, k, seed, n, sp)
    r = frozen_kernel("calcium", k, seed, n)
    grid, w = make_grid(float(r["half_width"]), int(r["grid_size"]))
    kern = NeuralEnergyKernel.from_theta([float(x) for x in r["theta"].split(";")], int(r["hidden"]), float(r["half_width"]))
    lk = kern.log_transition_matrix(grid)
    mu = stationary_log_density(kern, grid, w)
    clip = e88.clip_level(c96)
    fit = dict(checkpoint=int(r["checkpoint"]), at_cap=int(r["at_cap"]), n_params=int(r["n_params"]), val=np.nan,
               fit_wall=0.0, note=f"frozen {r['source']}", theta=r["theta"], frozen_dsm=float(r["frozen_dsm"]),
               sigma=float(np.median(S_train)))

    def test_windows(L):
        if L == 32:
            return sp["test"]
        W = [np.clip(e88.windows(neurons[i]["F"], L), -clip, clip) for i in sp["test_ids"]]
        S = [np.full(len(x), neurons[i]["sigma"]) for i, x in zip(sp["test_ids"], W)]
        W, S = np.concatenate(W), np.concatenate(S)
        keep = rng_for("e109-calcium-test", k, seed, L).permutation(len(W))[: int(cfg["calcium_cap_long"])]
        return W[keep], S[keep]

    def bundle(L):
        W, S = test_windows(L)
        if L == 32:
            return W, S, e88.noises("e88-test-noise", k, seed, W.shape)       # E96's own test windows and noise
        rng = rng_for("e109-calcium-noise", k, seed, L)
        return W, S, {t: rng.standard_normal(W.shape) for t in T_SCHEDULE}

    def kernel_score(L):
        W, S, xi = bundle(L)
        return dict(dsm=float(np.mean(list(e88.kernel_dsm(lk, grid, w, W, S, xi).values()))))

    def sigmas(m, L):
        return S_train[rng_for("e109-calcium-sigma", k, seed, n, L).integers(0, len(S_train), m)]

    Wv, _ = sp["val"]
    xi_v = e88.noises("e88-val-noise", k, seed, Wv.shape)
    long_neuron = sp["test_ids"]

    def long_ref(L, m):
        W = np.concatenate([np.clip(e88.windows(neurons[i]["F"], L), -clip, clip) for i in long_neuron])
        return W[:m]

    return dict(
        A=A, fit=fit, kernel_score=kernel_score, score=lambda pm, L: dict(dsm=net_dsm(pm, *bundle(L)[::2])),
        val_score=lambda pm: net_dsm(pm, Wv, xi_v),
        kernel_pm=lambda m, L=32: measured_pm(grid, w, lk, sigmas(m, L), mu),
        kernel_chain=lambda rng, m, L: _hidden_chain(lk, mu, grid, w, sigmas(m, L), rng, m, L),
        reference=lambda L, m, rng: test_windows(L)[0], exact=None, oracle_pm=None,
        heldout=lambda L: sp["val"][0] if L == 32 else None, long_ref=long_ref,
        meta=dict(sigma_median=float(np.median(S_train))))


def setup_alanine(cfg, ds, k, seed, n) -> dict:
    """alanine at d = 32 exactly as E106's 'ours' arm (clean ML on the 48^2 data grid, selection on the validation DSM),
    with the selected log-kernel kept."""
    import torch
    import e106_real_chains as e106
    from markov_score import grid_nd as gn
    torch.set_num_threads(int(cfg["torch_threads"]))
    c106 = dict(e106.SETTINGS, data_dir=cfg["e106_dir"], **cfg["e106_overrides"])
    A = e106.train_set(c106, "alanine", seed, n)
    U, axes = e106.kernel_grid(c106, "alanine")
    log_pi = gn.soft_marginal(A, U, axes)
    t0 = time.time()
    s = int(rng_for("e106-kernel-init", "alanine", seed, n, "ours").integers(0, 2**31 - 1))
    fc = gn.FitConfig(hidden=int(c106["hidden"]), lr=float(c106["k_lr"]), batch=int(c106["k_batch"]),
                      checkpoints=tuple(int(c) for c in c106["k_ladder"]), seed=s)
    ker, saved = gn.fit_clean(A, U, fc)
    dt = e106._dtype(c106)

    def pm_of(logK, s2, lp):
        return lambda Y, t: gn.posterior_mean(Y, t, U, logK, lp, sigma2=s2, dtype=dt)

    Wv, xi_v = e106.bundle(c106, "alanine", "val", 32)
    best, best_v = None, np.inf
    for step in sorted(saved):                                   # E106's rule
        state, extra = saved[step]
        try:
            v = float(np.mean(list(e106.dsm(pm_of(gn.log_matrix_of(ker, state), extra["sigma2"], log_pi), Wv,
                                            xi_v).values())))
        except FloatingPointError:
            v = np.inf
        if v < best_v:
            best, best_v = step, v
    state, extra = saved[best]
    logK = gn.log_matrix_of(ker, state)
    s2 = float(extra["sigma2"])
    lp_stat = gn.stationary_log_pi(logK)
    fit = dict(checkpoint=best, at_cap=int(best == max(saved)), n_params=gn.n_params(ker), val=best_v,
               fit_wall=time.time() - t0, note=f"sigma2={s2}", theta="", grid=len(U))

    def kernel_chain(rng, m, L):
        P = np.exp(logK - logK.max(1, keepdims=True))
        C = np.cumsum(P / P.sum(1, keepdims=True), axis=1)
        p0 = np.exp(lp_stat - lp_stat.max())
        idx = np.empty((m, L), dtype=np.int64)
        idx[:, 0] = np.searchsorted(np.cumsum(p0 / p0.sum()), rng.random(m), side="right").clip(0, len(U) - 1)
        for i in range(1, L):
            idx[:, i] = (C[idx[:, i - 1]] < rng.random(m)[:, None]).sum(1).clip(0, len(U) - 1)
        return U[idx]

    load = e106.load(c106, "alanine")
    win = lambda part, L: e106.windows(load[part], L, L)  # noqa: E731
    return dict(
        A=A, fit=fit, kernel_score=lambda L: dict(dsm=float(np.mean(list(e106.dsm(pm_of(logK, s2, log_pi), *e106.bundle(
            c106, "alanine", "test", L)).values())))),
        score=lambda pm, L: dict(dsm=float(np.mean(list(e106.dsm(pm, *e106.bundle(c106, "alanine", "test", L)).values())))),
        val_score=lambda pm: float(np.mean(list(e106.dsm(pm, Wv, xi_v).values()))),
        kernel_pm=lambda m: pm_of(logK, s2, lp_stat), kernel_chain=kernel_chain,
        reference=lambda L, m, rng: win("test", L), exact=None, oracle_pm=None, heldout=lambda L: win("val", L),
        long_ref=lambda L, m: win("test", L)[:m], meta=dict(mean=load["meta"]["mean"], sd=load["meta"]["sd"]),
        logK=logK, U=U)


SETUP = {"laplace": setup_synthetic, "field": setup_synthetic, "hairpin": setup_hairpin, "calcium": setup_calcium,
         "alanine": setup_alanine}


# ============================================================================================ one cell

def _cell(args):
    cfg, ds, k, seed, n, out = args
    import torch
    t_cell = time.time()
    out = Path(out)
    base = dict(dataset=ds, k=k, seed=seed, n=n)
    D = SETUP[ds](cfg, ds, k, seed, n)
    fit = D.pop("fit")
    rows = [{**base, "kind": "fit", "arm": "kernel", "L": 32, **fit}]
    tfm_pm, state, info = train_transformer(cfg, ds, k, seed, n, D["A"], D["val_score"])
    rows.append({**base, "kind": "fit", "arm": "transformer", "L": 32, **info})
    torch.save(state, ensure_dir(out / "models") / f"{ds}_k{k}_s{seed}_n{n}_transformer.pt")
    for L in cfg["lengths"]:
        for arm, fn in (("kernel", lambda L=L: D["kernel_score"](L)), ("transformer", lambda L=L: D["score"](tfm_pm, L))):
            t0 = time.time()
            rows.append({**base, "kind": "dsm", "arm": arm, "L": L, **fn(), "wall": time.time() - t0})
    ladder = np.geomspace(cfg["t_max"], cfg["t_min"], int(cfg["gen_steps"]) + 1)
    image = seed == int(cfg["image_seed"])
    keep = {}
    ch = DIM[ds]
    for L, m in zip(cfg["lengths"], cfg["n_gen"][ch]):
        shape = (m, L) if ch == 1 else (m, L, 2)
        R = D["reference"](L, m, rng_for("e109-ref", ds, k, seed, n, L))
        noise = lambda: rng_for("e109-gen-noise", ds, k, seed, n, L)  # noqa: E731  the same for every arm

        def add(arm, G, wall):
            r = {**base, "kind": "gen", "arm": arm, "L": L, **gen_metrics(G, R, cfg, seed), "wall": wall}
            rows.append(r)
            keep[f"{arm}_L{L}"] = G[: int(cfg["n_image"] if L == 32 else cfg["n_image_long"])]
            print(f"  [E109] {ds}{k or ''} s={seed} n={n} L={L} {arm:12s} pair_sw2={r['pair_sw2']:.4f} sw2={r['sw2']:.4f} "
                  f"cross={r['cross_gen']:.3f}/{r['cross_ref']:.3f} ({wall:.0f}s)", flush=True)

        arms = [("kernel", lambda: generate(D["kernel_pm"](m) if ds != "calcium" else D["kernel_pm"](m, L), shape,
                                            ladder, noise())),
                ("kernel_chain", lambda: _first(D["kernel_chain"](noise(), m, L))),
                ("transformer", lambda: generate(tfm_pm, shape, ladder, noise()))]
        if D["oracle_pm"] is not None:
            arms.append(("oracle", lambda: generate(D["oracle_pm"](m), shape, ladder, noise())))
            arms.append(("exact", lambda: D["exact"](L, m, rng_for("e109-exact2", ds, k, seed, n, L))))
        for arm, fn in arms:
            t0 = time.time()
            add(arm, fn(), time.time() - t0)
        if D["heldout"] is not None and L == 32:
            H = D["heldout"](L)
            if H is not None:
                add("heldout", H, 0.0)
        keep[f"reference_L{L}"] = R[: int(cfg["n_image"] if L == 32 else cfg["n_image_long"])]
    if image:
        np.savez_compressed(ensure_dir(out / "samples") / f"{ds}_k{k}_n{n}.npz", **keep)
        big = n == max(cfg["sizes"][ds]) and (ds != "calcium" or k == int(cfg["fig_calcium_set"]))
        if big:
            Lf, mf = int(cfg["fig_len"][ds]), int(cfg["n_fig"])
            shape = (mf, Lf) if ch == 1 else (mf, Lf, 2)
            rng = lambda: rng_for("e109-long-noise", ds, k)  # noqa: E731
            pm_k = D["kernel_pm"](mf) if ds != "calcium" else D["kernel_pm"](mf, Lf)
            chain = D["kernel_chain"](rng(), mf, Lf)
            longs = {"kernel": generate(pm_k, shape, ladder, rng()), "transformer": generate(tfm_pm, shape, ladder, rng()),
                     "kernel_chain": _first(chain), "data": D["long_ref"](Lf, mf)}
            if isinstance(chain, tuple):
                longs["kernel_chain_hidden"] = chain[1]
            if D["oracle_pm"] is not None:
                longs["oracle"] = generate(D["oracle_pm"](mf), shape, ladder, rng())
            np.savez_compressed(ensure_dir(out / "long") / f"{ds}_k{k}.npz", **longs,
                                **{f"meta_{a}": np.asarray(b) for a, b in D["meta"].items()})
    for r in rows:
        r["cell_wall"] = time.time() - t_cell
    print(f"  [E109] {ds}{k or ''} seed={seed} n={n} done in {time.time() - t_cell:.0f} s", flush=True)
    return rows


def _first(x):
    return x[0] if isinstance(x, tuple) else x


def _cells(cfg, out):
    cells = []
    for ds in cfg["datasets"]:
        ks = tuple(cfg["calcium_sets"]) if ds == "calcium" else (0,)
        for n in sorted(cfg["sizes"][ds], reverse=True):                 # the slow fits first
            for k in ks:
                for s in cfg["seeds"][ds]:
                    cells.append((cfg, ds, int(k), int(s), int(n), str(out)))
    return cells


def part_all(cfg, out, workers):
    rows = run_cells(_cells(cfg, out), _cell, workers, out, "e109.csv", key=lambda c: f"{c[1]}_k{c[2]}_s{c[3]}_n{c[4]}")
    write_csv(Path(out) / "e109.csv", rows)


def main() -> None:
    parser = experiment_parser("e109_generation_paper", "generation and length transfer with the paper's models")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    parts = {"all": ("fit, dsm at L = 32 and 128, generation and samples", lambda c, o: part_all(c, o, args.workers))}
    if args.list_parts:
        print("\n".join(parts))
        return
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
