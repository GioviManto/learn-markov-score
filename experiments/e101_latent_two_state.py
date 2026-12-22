#!/usr/bin/env python
"""E101 — a two-dimensional latent state for calcium: c (calcium) drives a (the indicator, what is observed).

Synthetic two-stage calcium (registry amendment of 22 Dec 2026), in units where a is standardised:

    c_t = gamma_c c_{t-1} + u_t            E84's spike innovation u (standardised c, Gaussian part s0 = min(0.10, sqrt(0.25 (1 - gamma_c^2))))
    a_t = d a_{t-1} + k c_{t-1} + eta z_t   d = gamma_b - kappa = 0.65, eta = 0.20, k fixed so that Var(a) = 1

with gamma_c in (0.90, 0.98), gamma_b 0.95, kappa 0.3, p 0.05. The exact score of a comes from 2-D grid BP with the true kernel
(markov_score.latent2_bp) on (401 c, 141 a) points over [-14, 14]^2; G1 checks it against (561, 201).

Arms, synthetic (EM from one noisy view per training chain, E61's rule; selection on the validation relative score error):
    latmix     the 2-D latent kernel (markov_score.latent2_kernel): c's kernel a C = 8 mixture innovation, a's step linear with
               unit gain, EM through 2-D grid BP on (141, 141) points (float32), E97's ladder
    latenergy  the same with c's kernel the energy kernel (width 16, E56's rate and inner steps, fresh_on_reject)
    pair       E97's pair-state kernel (Ar2MixtureKernel, C = 8) by EM through pair-state BP on 141 points, E97's ladder
    energy1    the first-order energy kernel by EM through grid BP (E99's arm) on 561 points, E56's ladder
Arms, real (E96's datasets 2, 4, 9, 7, 10, splits, windows, test noise and DSM loss through experiments/e88_spikefinder.py; EM from
one noisy view per window at its neuron's t0; selection on the validation DSM loss): latmix and latenergy. The pair-state and
first-order kernels on these data are E97's and E96's frozen outputs (the reader joins them).

Parts
-----
oracle   synthetic validation/test bundles with the exact posterior means, cached as npz -> oracle.csv
check    G1: the reference grid against (561, 201) on the first 64 test chains -> check.csv
timing   P5: wall time per chain-site of 2-D BP at the arms' grid and of pair-state BP at 141 points, one core -> timing.csv
synth    (setting, seed, n, arm), plus the true kernel at the arms' grid (the grid floor) -> synth.csv
real     (dataset, seed, n, arm) -> real.csv

PREDECLARED in experiments/registry/E101.json (design, amendment of 22 Dec 2026) before this file was written.

    python experiments/e101_latent_two_state.py --quick --output-dir outputs/E101_quick --workers 4
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e03_baselines as e03  # noqa: E402
import e56_kernel_families as e56  # noqa: E402
import e88_spikefinder as e88  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score.ar2_kernel import Ar2MixtureKernel, fit_pair_em  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402
from markov_score.calcium import CalciumChain  # noqa: E402
from markov_score.energy_kernel import NeuralEnergyKernel  # noqa: E402
from markov_score.kernels import MixtureInnovationKernel  # noqa: E402
from markov_score.latent2_bp import Latent2, latent2_bp_batch  # noqa: E402
from markov_score.latent2_kernel import Latent2Kernel, fit_latent2_em  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.pair_bp import pair_bp_batch, stationary_pair  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

T_SCHEDULE = e03.T_SCHEDULE
L_SITES = 32
SETTINGS_SYN = {"S90": 0.90, "S98": 0.98}
LADDER = (10, 20, 40, 80, 120, 160, 220, 300)          # E97's (E62's) ladder

SETTINGS = dict(
    e88.SETTINGS,
    # real data (E96's)
    datasets=(2, 4, 9, 7, 10), seeds=(0, 1, 2, 3), sizes=(512, 256, 64), real_arms=("latmix", "latenergy"),
    real_init_rho=e88.SETTINGS["em_init_rho"], real_init_var=e88.SETTINGS["em_init_var"],
    # synthetic
    settings=tuple(SETTINGS_SYN), gamma_b=0.95, kappa=0.3, p=0.05, eta=0.20, burn=300,
    syn_seeds=(0, 1, 2, 3), syn_sizes=(512, 256, 64), syn_n_val=256, syn_n_test=512,
    syn_arms=("latmix", "latenergy", "pair", "energy1"), syn_init_rho=0.3, syn_init_var=0.8,
    oracle_grid=(401, 141), check_grid=(561, 201), check_chains=64,
    # arms
    arm_grid=(141, 141), lat_ladder=LADDER, lat_d0=0.5, lat_s2_0=0.09, lat_float32=True, components=8,
    pair_grid=141, pair_ladder=LADDER, energy1_grid=561, energy1_ladder=e56.LADDER,
    energy_hidden=16, energy_lr=e56.SETTINGS["energy_lr"], energy_inner=e56.SETTINGS["energy_inner"],
    timing_chains=128, torch_threads=1, device="cpu", bundle_dir="",
)
QUICK = dict(
    e88.QUICK, datasets=(4,), seeds=(0,), sizes=(32,), syn_seeds=(0,), syn_sizes=(32,), syn_n_val=16, syn_n_test=16,
    oracle_grid=(61, 41), check_grid=(81, 61), check_chains=8, arm_grid=(41, 41), lat_ladder=(2, 4), pair_grid=41,
    pair_ladder=(2, 4), energy1_grid=101, energy1_ladder=(2, 4), energy_hidden=8, components=2, timing_chains=8,
)


# ---------------------------------------------------------------------------------------------- the synthetic chain

def syn_params(cfg, setting: str) -> dict:
    gc = float(SETTINGS_SYN[setting])
    s0 = float(min(0.10, np.sqrt(0.25 * (1.0 - gc ** 2))))
    d = float(cfg["gamma_b"] - cfg["kappa"])
    eta = float(cfg["eta"])
    F = (1.0 + d * gc) / ((1.0 - d * d) * (1.0 - d * gc))       # Var of x_t = d x_{t-1} + c_{t-1}, Var(c) = 1
    k = float(np.sqrt((1.0 - eta ** 2 / (1.0 - d * d)) / F))
    return {"gamma_c": gc, "s0": s0, "d": d, "k": k, "eta": eta, "p": float(cfg["p"])}


def syn_chain(cfg, setting) -> CalciumChain:
    q = syn_params(cfg, setting)
    return CalciumChain(q["gamma_c"], q["p"], q["s0"])


def syn_sample(cfg, setting: str, rng, n: int) -> np.ndarray:
    """n stationary windows of a (n, L): c and a run from 0 for `burn` steps first, every chain vectorised."""
    q = syn_params(cfg, setting)
    raw = syn_chain(cfg, setting).raw
    T = int(cfg["burn"]) + L_SITES
    z = rng.standard_normal((n, T))
    jump = rng.random((n, T)) < q["p"]
    J = rng.exponential(1.0, size=(n, T))
    z2 = rng.standard_normal((n, T))
    u = q["s0"] * z + np.where(jump, J / raw["s"], 0.0) - q["p"] / raw["s"]
    c = np.zeros((n, T))
    a = np.zeros((n, T))
    for t in range(1, T):
        c[:, t] = q["gamma_c"] * c[:, t - 1] + u[:, t]
        a[:, t] = q["d"] * a[:, t - 1] + q["k"] * c[:, t - 1] + q["eta"] * z2[:, t]
    return a[:, -L_SITES:]


def true_latent2(cfg, setting, sizes, dtype=torch.float64) -> tuple[Latent2, np.ndarray]:
    """the generating kernel on a (Gc, Ga) grid and the log of its stationary law."""
    q = syn_params(cfg, setting)
    gc, wc = make_grid(cfg["half_width"], int(sizes[0]))
    ga, wa = make_grid(cfg["half_width"], int(sizes[1]))
    lkc = syn_chain(cfg, setting).log_transition_matrix(gc)
    lka = -0.5 * (ga[:, None, None] - q["d"] * ga[None, None, :] - q["k"] * gc[None, :, None]) ** 2 / q["eta"] ** 2
    K = Latent2.from_logs(gc, wc, ga, wa, lkc, lka, dtype=dtype)
    return K, np.log(np.maximum(K.stationary(), 1e-300))


# ---------------------------------------------------------------------------------------------- bundles (cached)

def _bundle_file(cfg, setting, split, t) -> Path:
    return Path(cfg["bundle_dir"]) / f"{setting}_{split}_t{t:g}.npz"


def _split_chains(cfg, setting, split) -> np.ndarray:
    n = int(cfg["syn_n_val"] if split == "val" else cfg["syn_n_test"])
    return syn_sample(cfg, setting, rng_for(f"e101-{setting}-{split}-chains"), n)


def _noisy(setting, split, A, t) -> np.ndarray:
    al, de = alpha_delta(t)
    return al * A + np.sqrt(de) * rng_for(f"e101-{setting}-{split}-noise", t).standard_normal(A.shape)


def level_bundle(cfg, setting, split, t, K=None):
    """(X, m_ref, A) of one level: from the cache, else computed with the true kernel at the reference grid (and cached)."""
    n = int(cfg["syn_n_val"] if split == "val" else cfg["syn_n_test"])
    path = _bundle_file(cfg, setting, split, t) if cfg.get("bundle_dir") else None
    if path is not None and path.exists():
        z = np.load(path)
        if z["X"].shape[0] == n:
            return z["X"], z["m_ref"], z["A"]
    A = _split_chains(cfg, setting, split)
    X = _noisy(setting, split, A, t)
    Kt, lm = K if K is not None else true_latent2(cfg, setting, cfg["oracle_grid"])
    m = latent2_bp_batch(Kt, X, *alpha_delta(t), lm)[0]
    if path is not None:
        ensure_dir(path.parent)
        tmp = path.with_name(path.name + f".{os.getpid()}.tmp.npz")
        np.savez(tmp, X=X, m_ref=m, A=A)
        os.replace(tmp, path)
    return X, m, A


def bundle(cfg, setting, split) -> dict:
    return {t: level_bundle(cfg, setting, split, t) for t in T_SCHEDULE}


def _bundle_hash(b) -> str:
    return e03._bundle_hash({t: (X, m) for t, (X, m, _) in b.items()})


# ---------------------------------------------------------------------------------------------- scoring

def syn_pairs(means_fn, b) -> list[tuple[float, float, float, int]]:
    """per level (sq_err, sq_ref, dsm_sum, n): the relative score error against the exact means and the DSM loss
    sum (xi - xi_hat)^2 with xi = (X - alpha A)/sqrt(Delta), xi_hat = (X - alpha m)/sqrt(Delta). A non-finite posterior is
    a FloatingPointError."""
    out = []
    for t in T_SCHEDULE:
        X, m_ref, A = b[t]
        al, de = alpha_delta(t)
        with np.errstate(all="ignore"):
            m = means_fn(X, al, de)
        if not np.all(np.isfinite(m)):
            raise FloatingPointError(f"BP lost mass at t = {t}")
        e, r = e03._sq(m, m_ref, X, t, e03.REGIONS["all"])
        xi, xh = (X - al * A) / np.sqrt(de), (X - al * m) / np.sqrt(de)
        out.append((e, r, float(((xi - xh) ** 2).sum()), int(X.size)))
    return out


def oracle_dsm(b) -> float:
    """the exact posterior's DSM loss on a bundle, mean over the levels: the floor no estimator can go below."""
    out = []
    for t in T_SCHEDULE:
        X, m_ref, A = b[t]
        al, de = alpha_delta(t)
        out.append(float((((al * m_ref - al * A) / np.sqrt(de)) ** 2).mean()))
    return float(np.mean(out))


def _risk(pairs) -> float:
    return e03._risk([(e, r) for e, r, _, _ in pairs])


def _dsm(pairs) -> float:
    return float(np.mean([s / n for _, _, s, n in pairs]))


def real_dsm(means_fn, W, S, xi) -> dict[float, float]:
    """E88's DSM loss per level: BP on the clean chain with emission variance alpha^2 sigma^2 + Delta (one group per sigma)."""
    out = {}
    for t in T_SCHEDULE:
        al, de = alpha_delta(t)
        Y = al * W + np.sqrt(de) * xi[t]
        tot = 0.0
        for s, ix in e88._groups_by_sigma(S):
            v = al * al * s * s + de
            with np.errstate(all="ignore"):
                m = means_fn(Y[ix], al, v)
            if not np.all(np.isfinite(m)):
                raise FloatingPointError(f"BP lost mass at t = {t}")
            xh = np.sqrt(de) * (Y[ix] - al * m) / v
            tot += float(((xi[t][ix] - xh) ** 2).sum())
        out[t] = tot / W.size
    return out


# ---------------------------------------------------------------------------------------------- arms

def _grids(sizes, half_width):
    gc, wc = make_grid(half_width, int(sizes[0]))
    ga, wa = make_grid(half_width, int(sizes[1]))
    return gc, wc, ga, wa


def lat_init(cfg, arm, rho, var, tag) -> Latent2Kernel:
    if arm == "latmix":
        kc = MixtureInnovationKernel.init(int(cfg["components"]), rho=rho, var=var, rng=rng_for(f"e101-{arm}-init", *tag))
    elif arm == "latenergy":
        s = int(rng_for("e101-latenergy-init", *tag).integers(0, 2 ** 31 - 1))
        kc = NeuralEnergyKernel.init(hidden=int(cfg["energy_hidden"]), seed=s, half_width=cfg["half_width"],
                                     lr=cfg["energy_lr"], n_inner=cfg["energy_inner"], device=cfg["device"],
                                     fresh_on_reject=True)
    else:
        raise ValueError(arm)
    return Latent2Kernel(kc=kc, d=float(cfg["lat_d0"]), s2=float(cfg["lat_s2_0"]))


def lat_means(kernel: Latent2Kernel, grids, dtype):
    if not np.all(np.isfinite(kernel.theta)):
        raise FloatingPointError("non-finite kernel parameters")
    K = kernel.grid_kernel(*grids, dtype=dtype)
    lm = np.log(np.maximum(K.stationary(), 1e-300))
    return lambda X, al, de: latent2_bp_batch(K, X, al, de, lm)[0]


def pair_means(kernel, grid, w):
    if not np.all(np.isfinite(np.asarray(kernel.theta, float))):
        raise FloatingPointError("non-finite kernel parameters")
    lk2 = kernel.log_k2(grid, w)
    lm2 = np.log(np.maximum(stationary_pair(lk2, w), 1e-300))
    return lambda X, al, de: pair_bp_batch(grid, w, lk2, X, al, de, lm2)[0]


def _select(saved, score):
    """the checkpoint with the lowest validation score; a checkpoint whose BP loses mass cannot be selected."""
    curve, best, best_v = {}, None, np.inf
    for it in sorted(saved):
        try:
            v = float(score(saved[it]))
        except FloatingPointError:
            v = np.inf
        curve[it] = v
        if v < best_v:
            best, best_v = it, v
    if best is None:
        raise FloatingPointError("every checkpoint lost mass on the validation data")
    return best, best_v, ";".join(f"{a}:{b:.6g}" for a, b in sorted(curve.items()))


def _lat_info(kernel, info) -> dict:
    tr = np.asarray(info["ll_trace"], float)
    return {"d": float(kernel.d), "s2": float(kernel.s2), "rejected": int(info["rejected"]), "partial": int(info["partial"]),
            "stalled_at": int(info["stalled_at"]), "max_ll_drop": float(max(0.0, -np.min(np.diff(tr)))) if len(tr) > 1 else 0.0,
            "ll_first": float(tr[0]), "ll_last": float(tr[-1])}


# ---------------------------------------------------------------------------------------------- synthetic cells

def _one_view_groups(setting, A, seed, n):
    """E61's rule: the training chains split into twelve groups, one noisy view each at one of the twelve levels."""
    idx = np.array_split(rng_for(f"e101-{setting}-em-split", seed, n).permutation(len(A)), len(T_SCHEDULE))
    noise = rng_for(f"e101-{setting}-em-noise", seed, n)
    out = []
    for t, ix in zip(T_SCHEDULE, idx):
        al, de = alpha_delta(t)
        out.append((al * A[ix] + np.sqrt(de) * noise.standard_normal(A[ix].shape), al, de))
    return out


def _syn_cell(args):
    cfg, setting, seed, n, arm = args
    torch.set_num_threads(int(cfg["torch_threads"]))
    base = dict(setting=setting, seed=seed, n_chains=n, arm=arm)
    try:
        return _syn_cell_body(cfg, setting, seed, n, arm, base)
    except FloatingPointError as exc:
        print(f"  [E101] {setting} seed={seed} n={n} {arm} FAILED: {exc}", flush=True)
        return [{**base, "t": t, "failed": 1, "error": str(exc), "risk_pooled": np.nan} for t in T_SCHEDULE]


def _syn_cell_body(cfg, setting, seed, n, arm, base):
    t0 = time.perf_counter()
    val, test = bundle(cfg, setting, "val"), bundle(cfg, setting, "test")
    base = {**base, "val_bundle": _bundle_hash(val), "test_bundle": _bundle_hash(test)}
    if arm == "floor":                                   # the true kernel at the arms' grid: what the grid alone costs
        K, lm = true_latent2(cfg, setting, cfg["arm_grid"], torch.float32 if cfg["lat_float32"] else torch.float64)
        pairs = syn_pairs(lambda X, al, de: latent2_bp_batch(K, X, al, de, lm)[0], test)
        info = {"wall": time.perf_counter() - t0, "oracle_dsm": oracle_dsm(test)}
        return _rows(base, pairs, info)
    A = syn_sample(cfg, setting, rng_for(f"e101-{setting}-train", seed, n), n)
    groups = _one_view_groups(setting, A, seed, n)
    info: dict = {}
    if arm in ("latmix", "latenergy"):
        grids = _grids(cfg["arm_grid"], cfg["half_width"])
        dtype = torch.float32 if cfg["lat_float32"] else torch.float64
        k0 = lat_init(cfg, arm, cfg["syn_init_rho"], cfg["syn_init_var"], (setting, seed, n))
        saved, fit = fit_latent2_em(k0, grids, groups, cfg["lat_ladder"], dtype=dtype)
        t_fit = time.perf_counter() - t0
        best, best_v, curve = _select(saved, lambda k: _risk(syn_pairs(lat_means(k, grids, dtype), val)))
        k = saved[best]
        t1 = time.perf_counter()
        pairs = syn_pairs(lat_means(k, grids, dtype), test)
        info = {**_lat_info(k, fit), "sec_per_iter": fit["sec_per_iter"], "wall_fit": t_fit,
                "test_sec_per_chain_site": (time.perf_counter() - t1) / (len(T_SCHEDULE) * test[T_SCHEDULE[0]][0].size)}
    elif arm == "pair":
        grid, w = make_grid(cfg["half_width"], int(cfg["pair_grid"]))
        k0 = Ar2MixtureKernel.init(int(cfg["components"]), rho=cfg["syn_init_rho"], var=cfg["syn_init_var"],
                                   rng=rng_for("e101-pair-init", setting, seed, n))
        with np.errstate(all="ignore"):
            saved, sec = fit_pair_em(k0, grid, w, groups, set(int(c) for c in cfg["pair_ladder"]))
        t_fit = time.perf_counter() - t0
        best, best_v, curve = _select(saved, lambda k: _risk(syn_pairs(pair_means(k, grid, w), val)))
        k = saved[best]
        t1 = time.perf_counter()
        pairs = syn_pairs(pair_means(k, grid, w), test)
        info = {"sec_per_iter": sec, "wall_fit": t_fit, "phi1": float(k.phi[0]), "phi2": float(k.phi[1]),
                "test_sec_per_chain_site": (time.perf_counter() - t1) / (len(T_SCHEDULE) * test[T_SCHEDULE[0]][0].size)}
    elif arm == "energy1":
        ec = dict(cfg, ladder=tuple(cfg["energy1_ladder"]), grid_size=int(cfg["energy1_grid"]), energy_fresh=True)
        grid, w = make_grid(cfg["half_width"], int(cfg["energy1_grid"]))
        k0 = e56._init_kernel(ec, "energy", seed, n, int(cfg["energy_hidden"]))
        vb = {t: (X, m) for t, (X, m, _) in val.items()}
        k, fi = e56._fit_and_select(ec, k0, groups, grid, w, vb)
        from markov_score.bp_grid import grid_bp_batch
        lk = k.log_transition_matrix(grid)
        pairs = syn_pairs(lambda X, al, de: grid_bp_batch(grid, w, lk, X, al, de)[0], test)
        best, best_v, curve = fi["checkpoint"], fi["val_risk"], fi["val_curve"]
        info = {"sec_per_iter": fi["sec_per_iter"], "wall_fit": fi["wall"], "converged": fi["converged"]}
    else:
        raise ValueError(f"unknown arm {arm!r}")
    top = max(int(i) for i in cfg[{"energy1": "energy1_ladder", "pair": "pair_ladder"}.get(arm, "lat_ladder")])
    info.update(checkpoint=best, at_cap=int(best == top),
                val_risk=best_v, val_curve=curve, n_params=int(np.asarray(k.theta).size), wall=time.perf_counter() - t0,
                theta=";".join(f"{v:.10g}" for v in np.asarray(k.theta, float)))
    print(f"  [E101] {setting} seed={seed} n={n:>4} {arm:9s} ck={best}", flush=True)
    return _rows(base, pairs, info)


def _rows(base, pairs, info):
    pooled, dsm = _risk(pairs), _dsm(pairs)
    return [{**base, **info, "t": t, "sq_err": e, "sq_ref": r, "dsm": s / m, "risk_pooled": pooled, "dsm_mean": dsm,
             "failed": 0} for t, (e, r, s, m) in zip(T_SCHEDULE, pairs)]


# ---------------------------------------------------------------------------------------------- real cells

def _real_cell(args):
    cfg, k, seed, n, arm = args
    torch.set_num_threads(int(cfg["torch_threads"]))
    try:
        return _real_cell_body(cfg, k, seed, n, arm)
    except FloatingPointError as e:
        return [dict(dataset=k, seed=seed, n_req=n, arm=arm, metric="failed", level=-1, value=np.nan, failed=1, error=str(e))]


def _real_cell_body(cfg, k, seed, n, arm):
    t0 = time.perf_counter()
    neurons = e88.load_dataset(cfg, k)
    sp = e88.split(cfg, k, seed, neurons)
    W, S = e88.train_set(cfg, k, seed, n, sp)
    grids = _grids(cfg["arm_grid"], cfg["half_width"])
    dtype = torch.float32 if cfg["lat_float32"] else torch.float64
    k0 = lat_init(cfg, arm, cfg["real_init_rho"], cfg["real_init_var"], (k, seed, n))
    saved, fit = fit_latent2_em(k0, grids, e88.em_groups(W, S), cfg["lat_ladder"], dtype=dtype)
    t_fit = time.perf_counter() - t0
    Wv, Sv = sp["val"]
    xi_v = e88.noises("e88-val-noise", k, seed, Wv.shape)
    best, best_v, curve = _select(saved, lambda kk: np.mean(list(real_dsm(lat_means(kk, grids, dtype), Wv, Sv, xi_v).values())))
    kb = saved[best]
    Wt, St = sp["test"]
    xi_t = e88.noises("e88-test-noise", k, seed, Wt.shape)
    per = real_dsm(lat_means(kb, grids, dtype), Wt, St, xi_t)
    base = dict(dataset=k, seed=seed, n_req=n, n_train=len(W), arm=arm, checkpoint=best,
                at_cap=int(best == max(int(i) for i in cfg["lat_ladder"])), n_params=int(len(kb.theta)),
                wall=time.perf_counter() - t0, wall_fit=t_fit, sec_per_iter=fit["sec_per_iter"], val_dsm=best_v,
                val_curve=curve, sigma_med=float(np.median(S)), **_lat_info(kb, fit), failed=0,
                theta=";".join(f"{x:.10g}" for x in np.asarray(kb.theta, float)))
    rows = [{**base, "metric": "dsm", "level": t, "value": v} for t, v in per.items()]
    rows.append({**base, "metric": "dsm", "level": -1, "value": float(np.mean(list(per.values())))})
    print(f"  [E101] real d{k} seed={seed} n={n:>4} {arm:9s} ck={best}", flush=True)
    return rows


# ---------------------------------------------------------------------------------------------- oracle, check, timing

def _oracle_cell(args):
    cfg, setting, split, t = args
    t0 = time.time()
    level_bundle(cfg, setting, split, t)
    return [{"setting": setting, "split": split, "t": t, "wall": time.time() - t0, "failed": 0}]


def _check_cell(args):
    cfg, setting, t = args
    m = int(cfg["check_chains"])
    A = _split_chains(cfg, setting, "test")
    X = _noisy(setting, "test", A, t)[:m]              # the first m rows of the test bundle's own noisy level
    al, de = alpha_delta(t)
    Kc, lc = true_latent2(cfg, setting, cfg["oracle_grid"])
    Kf, lf = true_latent2(cfg, setting, cfg["check_grid"])
    coarse = latent2_bp_batch(Kc, X, al, de, lc)[0]
    fine = latent2_bp_batch(Kf, X, al, de, lf)[0]
    e, r = e03._sq(coarse, fine, X, t, e03.REGIONS["all"])
    return [{"setting": setting, "t": t, "sq_err": e, "sq_ref": r, "grid": "x".join(map(str, cfg["oracle_grid"])),
             "ref_grid": "x".join(map(str, cfg["check_grid"])), "failed": 0}]


def _timing_cell(args):
    """P5: per chain-site wall time of 2-D BP (arms' grid, the arms' dtype) and of pair-state BP (141 points), one core, on
    the first `timing_chains` chains of setting S90's test bundle at every level."""
    cfg, _ = args
    torch.set_num_threads(1)
    b = bundle(cfg, cfg["settings"][0], "test")
    m = int(cfg["timing_chains"])
    K, lm = true_latent2(cfg, cfg["settings"][0], cfg["arm_grid"], torch.float32 if cfg["lat_float32"] else torch.float64)
    grid, w = make_grid(cfg["half_width"], int(cfg["pair_grid"]))
    pk = Ar2MixtureKernel.init(int(cfg["components"]), rho=0.9, var=0.19, rng=rng_for("e101-timing"))
    lk2 = pk.log_k2(grid, w)
    lm2 = np.log(np.maximum(stationary_pair(lk2, w), 1e-300))
    out = []
    for name, fn in (("latent2", lambda X, al, de: latent2_bp_batch(K, X, al, de, lm)),
                     ("pair", lambda X, al, de: pair_bp_batch(grid, w, lk2, X, al, de, lm2))):
        t0 = time.perf_counter()
        for t in T_SCHEDULE:
            fn(b[t][0][:m], *alpha_delta(t))
        sec = time.perf_counter() - t0
        out.append({"bp": name, "grid": "x".join(map(str, cfg["arm_grid"])) if name == "latent2" else str(cfg["pair_grid"]),
                    "sec_per_chain_site": sec / (len(T_SCHEDULE) * m * L_SITES), "failed": 0})
    return out


# ---------------------------------------------------------------------------------------------- parts

def part_oracle(cfg, out, workers):
    cells = [(cfg, s, sp, t) for s in cfg["settings"] for sp in ("test", "val") for t in T_SCHEDULE]
    write_csv(Path(out) / "oracle.csv", run_cells(cells, _oracle_cell, workers, out, "oracle.csv",
                                                  key=lambda c: f"{c[1]}_{c[2]}_t{c[3]:g}"))


def part_check(cfg, out, workers):
    cells = [(cfg, s, t) for s in cfg["settings"] for t in T_SCHEDULE]
    write_csv(Path(out) / "check.csv", run_cells(cells, _check_cell, workers, out, "check.csv",
                                                 key=lambda c: f"{c[1]}_t{c[2]:g}"))


def part_timing(cfg, out, workers):
    write_csv(Path(out) / "timing.csv", run_cells([(cfg, 0)], _timing_cell, 1, out, "timing.csv", key=lambda c: "timing"))


def syn_cells(cfg):
    """the longest cells first (largest n), so a cell starts early in a partition window."""
    cells = [(cfg, s, seed, n, a) for n in sorted(cfg["syn_sizes"], reverse=True) for a in cfg["syn_arms"]
             for s in cfg["settings"] for seed in cfg["syn_seeds"]]
    return cells + [(cfg, s, 0, 0, "floor") for s in cfg["settings"]]


def real_cells(cfg):
    return [(cfg, k, s, n, a) for n in sorted(cfg["sizes"], reverse=True) for a in cfg["real_arms"]
            for k in cfg["datasets"] for s in cfg["seeds"]]


def part_synth(cfg, out, workers):
    write_csv(Path(out) / "synth.csv", run_cells(syn_cells(cfg), _syn_cell, workers, out, "synth.csv",
                                                 key=lambda c: f"{c[1]}_s{c[2]}_n{c[3]}_{c[4]}"))


def part_real(cfg, out, workers):
    write_csv(Path(out) / "real.csv", run_cells(real_cells(cfg), _real_cell, workers, out, "real.csv",
                                                key=lambda c: f"d{c[1]}_s{c[2]}_n{c[3]}_{c[4]}"))


def main() -> None:
    parser = experiment_parser("e101_latent_two_state", "two-dimensional latent state: synthetic two-stage calcium and real calcium")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    out = ensure_dir(args.output_dir)
    if not cfg["bundle_dir"]:
        cfg["bundle_dir"] = str(out / "bundles")
    w = args.workers
    parts = {"oracle": ("exact posterior means of the synthetic validation and test bundles", lambda c, o: part_oracle(c, o, w)),
             "check": ("G1: reference grid refinement", lambda c, o: part_check(c, o, w)),
             "timing": ("P5: BP wall time per chain-site, one core", lambda c, o: part_timing(c, o, w)),
             "synth": ("synthetic arms", lambda c, o: part_synth(c, o, w)),
             "real": ("real-calcium arms", lambda c, o: part_real(c, o, w))}
    if args.list_parts:
        print("\n".join(parts)); return
    selected = select_parts(parts, args.only)
    tag = "_".join(selected) if args.only else "all"
    resolved = {"n_sites": L_SITES, "t_schedule": list(T_SCHEDULE), "quick": args.quick, "parts": list(selected),
                "overrides": args.set, "syn_params": {s: syn_params(cfg, s) for s in cfg["settings"]}, **cfg}
    write_json(out / f"params_{tag}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(cfg, out)


if __name__ == "__main__":
    main()
