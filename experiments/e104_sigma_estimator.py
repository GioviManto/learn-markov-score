#!/usr/bin/env python
"""E104 — the calcium noise-level estimator: does E88's lag 0-2 estimator fail on second-order data, and does it matter?

    F = c + sigma z,   E0: sigma^2 = C0 - C1^2 / C2                          (E88; exact for a geometric autocovariance)
                       E1: sigma^2 = C0 - (V1 + V2),  C_k ~ V1 g1^k + V2 g2^k on k = 1..6   (two exponentials, AR(2)-aware)
                       E2: Welch density over [fs/4, fs/2] times fs/2         (E88's rejected periodogram estimator)

Cells (one run_cells call, one CSV)
-----------------------------------
g1      E88's G2 synthetic check (calcium_a, tag e88-g2, 64 traces of 3000, sigma 0.3) recomputed with E0 (gate G1), E1, E2
syn     per (rung, seed): 64 traces of E99's rungs R0-R5 (3000 sites after a 200-site burn-in), the same chains and the same
        unit noise at sigma in (0.05, 0.15, 0.3, 0.5); per (sigma, estimator) the median over traces of the raw estimate
real    per dataset: every neuron's estimate on E88's preprocessed 25 Hz trace, raw and clipped as E88 clips
refit   per (dataset, estimator): E88's energy cell (n = 256, seed 0, grid 561, E56 ladder, tags e88-*) with every
        neuron's sigma taken from the estimator; the E0 cell is E88's own cell (gate G3)

PREDECLARED in experiments/registry/E104.json (design 27 Nov; amendment 22 Dec: cell definitions, E1's fit, the real-data
summary, the refit and G3) before this file was written.

    python experiments/e104_sigma_estimator.py --quick --output-dir outputs/E104_quick --workers 4
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e88_spikefinder as e88  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score import calcium_ladder as cl  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

RUNGS = ("R0", "R1", "R2", "R3", "R4", "R5")
ESTIMATORS = ("E0", "E1", "E2")
E1_STARTS = (0.95, 0.7, 0.3, -0.3)
G_BOUND = 0.999

SETTINGS = dict(rungs=RUNGS, noise_sds=(0.05, 0.15, 0.3, 0.5), seeds=(0, 1, 2, 3), n_traces=64, trace_len=3000,
                burn_in=200, datasets=tuple(range(1, 11)), estimators=ESTIMATORS, refit_estimators=ESTIMATORS,
                refit_n=256, refit_seed=0, refit_arm="energy", e1_lags=6, g1_traces=64, g1_len=3000, g1_sigma=0.3,
                e88_quick=False, e88_overrides={})
QUICK = dict(rungs=("R0", "R2"), noise_sds=(0.15, 0.3), seeds=(0,), n_traces=4, trace_len=800, datasets=(4,),
             refit_estimators=("E0", "E1"), refit_n=64, g1_traces=4, g1_len=800, e88_quick=True)


# ------------------------------------------------------------------------------------------- estimators

def autocov(x: np.ndarray, max_lag: int) -> np.ndarray:
    """C_k = mean over i of x_i x_{i+k} after removing the mean, k = 0..max_lag (E88's convention)."""
    x = np.asarray(x, float) - float(np.mean(x))
    n = len(x)
    return np.array([float(np.mean(x[k:] * x[: n - k])) for k in range(max_lag + 1)])


def _two_exp_fit(c: np.ndarray, g: np.ndarray):
    """For fixed (g1, g2): V by linear least squares on lags 1..L; returns (squared residual, V)."""
    k = np.arange(1, len(c))
    A = np.stack([np.power(g[0], k), np.power(g[1], k)], axis=1)
    V, *_ = np.linalg.lstsq(A, c[1:], rcond=None)
    r = A @ V - c[1:]
    return float(r @ r), V


def noise_sd_two_exp(x: np.ndarray, lags: int = 6) -> float:
    """E1 (amendment 22 Dec): C_k = V1 g1^k + V2 g2^k on k = 1..lags, g in [-0.999, 0.999] by L-BFGS-B from the six
    starts g1 > g2 in E1_STARTS, best residual kept; sigma^2 = max(C0 - V1 - V2, 0)."""
    from scipy.optimize import minimize

    c = autocov(x, lags)
    best = None
    for g1 in E1_STARTS:
        for g2 in E1_STARTS:
            if not g1 > g2:
                continue
            res = minimize(lambda g: _two_exp_fit(c, g)[0], x0=np.array([g1, g2]), method="L-BFGS-B",
                           bounds=[(-G_BOUND, G_BOUND)] * 2)
            if np.isfinite(res.fun) and (best is None or res.fun < best[0]):
                best = (float(res.fun), np.asarray(res.x, float))
    if best is None:
        return float("nan")
    _, V = _two_exp_fit(c, best[1])
    s2 = float(c[0] - V.sum())
    return float(np.sqrt(max(s2, 0.0))) if np.isfinite(s2) else float("nan")


def noise_sd_e1(x: np.ndarray) -> float:
    return noise_sd_two_exp(x, int(SETTINGS["e1_lags"]))


EST_FN = {"E0": e88.noise_sd, "E1": noise_sd_e1, "E2": e88.noise_sd_psd}


def clipped(v: float) -> float:
    """E88's rule (preprocess): NaN -> the upper clip, then clip to (0.05, 0.95)."""
    lo, hi = e88.SETTINGS["sigma_clip"]
    return float(np.clip(v if np.isfinite(v) else hi, lo, hi))


# ------------------------------------------------------------------------------------------- cells

def _g1_cell(cfg):
    """E88's part_check G2 loop, unchanged (CalciumChain(0.90, 0.05), tag e88-g2, sigma 0.3), with all three estimators."""
    from markov_score.calcium import CalciumChain
    chain = CalciumChain(0.90, 0.05)
    rng = rng_for("e88-g2", 0)
    est = {e: [] for e in ESTIMATORS}
    for _ in range(int(cfg["g1_traces"])):
        c = chain.sample(rng, int(cfg["g1_len"]))
        F = c + cfg["g1_sigma"] * rng.standard_normal(len(c))
        for e in ESTIMATORS:
            est[e].append(EST_FN[e](F))
    return [dict(part="g1", estimator=e, sigma=cfg["g1_sigma"], value=float(np.median(v)), frac_nan=float(np.mean(~np.isfinite(v))),
                 failed=0) for e, v in est.items()]


def _syn_cell(cfg, rung, seed):
    t0 = time.time()
    r = cl.make_rungs()[rung]
    rc = rng_for("e104-chains", rung, seed)
    rz = rng_for("e104-noise", rung, seed)
    L, B, M = int(cfg["trace_len"]), int(cfg["burn_in"]), int(cfg["n_traces"])
    A = np.stack([np.asarray(r.sample(rc, L + B), float)[B:] for _ in range(M)])
    Z = rz.standard_normal(A.shape)
    rows, arrays = [], {}
    for sd in cfg["noise_sds"]:
        F = A + float(sd) * Z
        for e in cfg["estimators"]:
            v = np.array([EST_FN[e](f) for f in F])
            arrays[f"{e}_sd{sd:g}"] = v
            fin = np.isfinite(v)
            frac_nan = float(np.mean(~fin))
            failed = int(frac_nan > 0.5)
            value = float(np.median(v[fin])) if fin.any() and not failed else float("nan")
            rows.append(dict(part="syn", rung=rung, seed=seed, sigma=float(sd), estimator=e, value=value,
                             rel_err=abs(value - sd) / sd if np.isfinite(value) else float("nan"), frac_nan=frac_nan,
                             failed=failed, n_traces=M, trace_len=L, clean_var=float(A.var()), wall=time.time() - t0))
    return rows, arrays


def _real_cell(cfg, k):
    neurons = e88.load_dataset(cfg["_e88"], k)
    rows = []
    for nu in neurons:
        for e in cfg["estimators"]:
            v = float(EST_FN[e](nu["F"]))
            rows.append(dict(part="real", dataset=k, neuron=int(nu["neuron"]), estimator=e, value=v, value_clipped=clipped(v),
                             n_sites=len(nu["F"]), failed=0))
    return rows


def _refit_cell(cfg, k, est):
    """E88's energy cell with every neuron's sigma from `est` (amendment 22 Dec, point 4): e88.preprocess looks up
    e88.noise_sd at call time, so the cell sets it here, in its own process, before E88's cell body runs."""
    e88.noise_sd = EST_FN[est]
    try:
        rows = e88._kernel_cell((cfg["_e88"], k, int(cfg["refit_seed"]), int(cfg["refit_n"]), cfg["refit_arm"]))
    finally:
        e88.noise_sd = EST_FN["E0"]
    return [{"part": "refit", "estimator": est, **r} for r in rows]


def _cell(args):
    cfg, kind, a, b = args
    if kind == "g1":
        return _g1_cell(cfg)
    if kind == "syn":
        rows, arrays = _syn_cell(cfg, a, b)
        out = Path(cfg["_out"]) / "arrays"
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / f"syn_{a}_s{b}.npz", **arrays)
        return rows
    if kind == "real":
        return _real_cell(cfg, a)
    if kind == "refit":
        return _refit_cell(cfg, a, b)
    raise ValueError(kind)


def _key(c) -> str:
    _, kind, a, b = c
    return {"g1": "g1", "syn": f"syn_{a}_s{b}", "real": f"real_d{a}", "refit": f"refit_d{a}_{b}"}[kind]


def cells(cfg):
    """the refits first (about 2 h each on the cluster), then the cheap cells."""
    out = [(cfg, "refit", k, e) for e in cfg["refit_estimators"] for k in cfg["datasets"]]
    out += [(cfg, "syn", r, s) for r in cfg["rungs"] for s in cfg["seeds"]]
    out += [(cfg, "real", k, None) for k in cfg["datasets"]]
    out.append((cfg, "g1", None, None))
    return out


def part_cells(cfg, out, workers):
    cfg = dict(cfg, _out=str(out))
    c88 = dict(e88.SETTINGS)
    if cfg["e88_quick"]:
        c88.update(e88.QUICK)
    c88.update(cfg["e88_overrides"])
    c88["datasets"] = tuple(cfg["datasets"])
    cfg["_e88"] = c88
    rows = run_cells(cells(cfg), _cell, workers, out, "e104.csv", key=_key)
    write_csv(Path(out) / "e104.csv", rows)


def main() -> None:
    parser = experiment_parser("e104_sigma_estimator", "Calcium noise-level estimators: synthetic check, real data, refit")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"cells": ("sigma estimators: g1, synthetic rungs, real neurons, energy refits", lambda c, o: part_cells(c, o, w))}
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
