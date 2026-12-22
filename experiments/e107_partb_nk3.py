#!/usr/bin/env python
"""E107 part B -- the three-lag neural kernel nk3_h32 on fractional Gaussian noise, against the order-3 floor.

    K3(a_t | a_{t-1}, a_{t-2}, a_{t-3}) = exp(-E_theta(a_{t-3}, a_{t-2}, a_{t-1}, a_t)) / Z     (31-point grid on [-8, 8])

fitted by clean ML (quadruple histogram, E105's ladder and selection) on E105's nk2_h32 training draws and scored by
three-lag-state BP (markov_score.triple_bp) on E83's test bundles, with the pooled relative score error of E83/E105.

Parts
-----
g4      the grid check: the best order-3 Gaussian chain of each H, three-lag BP on the 31- and 61-point grids on the first 64
        test chains at the twelve levels -> g4.csv (pooled relative difference; registered tolerance 2e-2)
cells   nk3_h32 at H in (0.3, 0.6, 0.7, 0.8, 0.9) x seeds 0-7 x n in (2048, 512) -> arms.csv

PREDECLARED in experiments/registry/E107.json (G4, P7, P8; part B amendment of 22 Dec 2026) before this file was written.

    python experiments/e107_partb_nk3.py --quick --output-dir outputs/E107_nk3_quick --workers 2
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e03_baselines as e03  # noqa: E402
import e62_second_order as e62  # noqa: E402
import e83_fgn as e83  # noqa: E402
import e105_fgn_kernels as e105  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402
from markov_score.neural_triple_kernel import NeuralTripleEnergyKernel  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.triple_bp import clean_quadruples, stationary_triple, triple_bp_batch  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

T_SCHEDULE, D = e105.T_SCHEDULE, e105.D_MAIN
H_B = (0.3, 0.6, 0.7, 0.8, 0.9)
ARM = "nk3_h32"

SETTINGS = dict(e105.SETTINGS, hurst_b=H_B, sizes_b=(2048, 512), nk3_grid=31, nk3_hidden=32,
                nk3_ladder=tuple(e105.SETTINGS["nk2_ladder"]), g4_grid=61, g4_chains=64)
QUICK = dict(e105.QUICK, hurst_b=(0.8,), sizes_b=(32,), nk3_grid=11, nk3_hidden=8, nk3_ladder=(2, 4), g4_grid=21,
             g4_chains=8)


# ---------------------------------------------------------------------------------------- the order-3 Gaussian chain (G4)

def order3_chain(H: float):
    """Yule-Walker AR(3) of fGn's autocorrelation: (phi1, phi2, phi3) on (a_{t-1}, a_{t-2}, a_{t-3}), innovation variance."""
    r = e83.fgn_cov(H, 4)[0]
    T = np.array([[r[abs(a - b)] for b in range(3)] for a in range(3)])
    phi = np.linalg.solve(T, r[1:4])
    return phi, float(1.0 - phi @ r[1:4])


def gauss_log_k3(grid, w, phi, s2):
    i, j, k, l = np.meshgrid(grid, grid, grid, grid, indexing="ij")
    lk = -0.5 * (l - (phi[0] * k + phi[1] * j + phi[2] * i)) ** 2 / s2
    return lk - np.log(np.sum(np.exp(lk) * w, axis=-1, keepdims=True))


def _means(grid, w, lk3, X, t, mu3=None):
    mu3 = stationary_triple(lk3, w) if mu3 is None else mu3
    al, de = alpha_delta(t)
    return triple_bp_batch(grid, w, lk3, X, al, de, np.log(np.maximum(mu3, 1e-300)))[0]


def _g4_cell(args):
    cfg, H = args
    t0 = time.time()
    phi, s2 = order3_chain(H)
    test = e105.bundle(cfg, "test", H, 0, D)
    m = int(cfg["g4_chains"])
    out = {}
    for size in (int(cfg["nk3_grid"]), int(cfg["g4_grid"])):
        grid, w = make_grid(cfg["half_width"], size)
        lk3 = gauss_log_k3(grid, w, phi, s2)
        mu3 = stationary_triple(lk3, w)
        out[size] = {t: _means(grid, w, lk3, X[:m], t, mu3) for t, (X, _) in test.items()}
    lo, hi = int(cfg["nk3_grid"]), int(cfg["g4_grid"])
    pairs = [e03._sq(out[lo][t], out[hi][t], test[t][0][:m], t, slice(0, D)) for t in T_SCHEDULE]
    return [dict(part="g4", hurst=H, grid_lo=lo, grid_hi=hi, chains=m, rel_diff=e03._risk(pairs),
                 phi1=float(phi[0]), phi2=float(phi[1]), phi3=float(phi[2]), innov_var=s2, wall=time.time() - t0)]


# ---------------------------------------------------------------------------------------- nk3: clean ML and scoring

def cond_mean_coefs(lk3, grid, w, mu3=None):
    """D3: the stationary-law weighted least-squares fit of the kernel's conditional mean E[a_t | a_{t-1}, a_{t-2}, a_{t-3}]
    on (a_{t-1}, a_{t-2}, a_{t-3}) (no intercept), to set beside the order-3 Yule-Walker coefficients."""
    mu3 = stationary_triple(lk3, w) if mu3 is None else mu3
    m = np.sum(np.exp(lk3) * (w * grid), axis=-1)                              # m[i, j, k] = E[a_t | i, j, k]
    pw = (mu3 * w[:, None, None] * w[None, :, None] * w[None, None, :]).ravel()
    i, j, k = np.meshgrid(grid, grid, grid, indexing="ij")
    Z = np.stack([k.ravel(), j.ravel(), i.ravel()], axis=1)                     # columns: lag 1, lag 2, lag 3
    return np.linalg.solve(Z.T @ (Z * pw[:, None]), Z.T @ (m.ravel() * pw))


def _triple_pairs(kernel, grid, w, bundle):
    lk3 = kernel.log_k3(grid, w)
    mu3 = stationary_triple(lk3, w)
    return [e03._sq(_means(grid, w, lk3, X, t, mu3), m_ref, X, t, e03.REGIONS["all"]) for t, (X, m_ref) in bundle.items()]


def fit_clean_triple(cfg, kernel, A, grid, w, val, ladder):
    """E105's fit_clean_pair one lag further: M-steps on the clean quadruple histogram, checkpoints on the ladder, the one
    with the lowest validation risk kept."""
    xi4, t0, saved, cur = clean_quadruples(grid, A), time.perf_counter(), {}, kernel
    top = max(ladder)
    for it in range(top + 1):
        if it in ladder:
            saved[it] = cur
        if it < top:
            cur = cur.m_step(xi4, grid, w)
    curve = {}
    for it in sorted(saved):
        try:
            curve[it] = e03._risk(_triple_pairs(saved[it], grid, w, val))
        except FloatingPointError:
            curve[it] = np.inf
    best = min(curve, key=curve.get)
    k = saved[best]
    return k, {"checkpoint": best, "at_cap": int(best == top), "wall": time.perf_counter() - t0, "val_risk": curve[best],
               "n_params": int(np.asarray(k.theta).size), "final_lr": float(k.lr),
               "stalled": int(float(k.lr) < 1e-10 and best == top), "fit_slope": np.nan,
               "val_curve": ";".join(f"{a}:{b:.6f}" for a, b in sorted(curve.items()))}


def _nk3_cell(args):
    cfg, H, seed, n = args
    import torch
    torch.set_num_threads(int(cfg["torch_threads"]))
    e03.N_SITES = D
    e03.REGIONS["all"] = slice(0, D)
    val, test = e105.bundle(cfg, "val", H, seed, D), e105.bundle(cfg, "test", H, seed, D)
    base = {"d": D, "hurst": H, "seed": seed, "n_chains": n, "val_bundle": e03._bundle_hash(val),
            "test_bundle": e03._bundle_hash(test), "grid": int(cfg["nk3_grid"])}
    try:
        A = e105.sample(H, rng_for("e83-train", H, seed, n), n, D)          # E105's nk2_h32 draws (d = 32: no extra tag)
        grid, w = make_grid(cfg["half_width"], int(cfg["nk3_grid"]))
        s0 = int(rng_for("e107-nk3-init", H, seed, n).integers(0, 2**31 - 1))
        k0 = NeuralTripleEnergyKernel.init(hidden=int(cfg["nk3_hidden"]), seed=s0, half_width=cfg["half_width"],
                                           lr=cfg["pair_energy_lr"], n_inner=cfg["energy_inner"])
        k, info = fit_clean_triple(cfg, k0, A, grid, w, val, set(cfg["nk3_ladder"]))
        pairs = _triple_pairs(k, grid, w, test)
        c = cond_mean_coefs(k.log_k3(grid, w), grid, w)
        yw, s2 = order3_chain(H)
        info.update(coef1=float(c[0]), coef2=float(c[1]), coef3=float(c[2]), yw1=float(yw[0]), yw2=float(yw[1]),
                    yw3=float(yw[2]))
        wdir = Path(cfg["_out"]) / "weights"
        wdir.mkdir(parents=True, exist_ok=True)
        np.savez(wdir / f"H{H:.2f}_s{seed}_n{n}_{ARM}.npz", theta=k.theta, checkpoint=info["checkpoint"])
    except FloatingPointError as exc:                 # E33 amendment 3: a failed fit is a row, and it counts against
        print(f"  [E107B] H={H:.2f} seed={seed} n={n:>5} {ARM} FAILED: {exc}", flush=True)
        return [{**base, "arm": ARM, "t": t, "failed": 1, "stop_reason": f"FloatingPointError: {exc}",
                 "risk_pooled": np.nan} for t in T_SCHEDULE]
    rows = e62._rows(base, ARM, pairs, info)
    print(f"  [E107B] H={H:.2f} seed={seed} n={n:>5} {ARM} done ({info['wall']:.0f} s fit)", flush=True)
    return rows


def _cell(args):
    return _g4_cell(args[1:]) if args[0] == "g4" else _nk3_cell(args[1:])


def _key(c):
    if c[0] == "g4":
        return f"g4_H{c[2]:.2f}"
    _, _, H, s, n = c
    return f"H{H:.2f}_s{s}_n{n}_{ARM}"


def part_g4(cfg, out, workers):
    cs = [("g4", cfg, H) for H in cfg["hurst_b"]]
    write_csv(Path(out) / "g4.csv", run_cells(cs, _cell, workers, out, "g4.csv", key=_key))


def part_cells(cfg, out, workers):
    cfg = dict(cfg, _out=str(out))
    cs = [("nk3", cfg, H, s, n) for n in cfg["sizes_b"] for H in cfg["hurst_b"] for s in cfg["seeds"]]
    print(f"  nk3 cells: {len(cs)}", flush=True)
    write_csv(Path(out) / "arms.csv", run_cells(cs, _cell, workers, out, "arms.csv", key=_key))


def main() -> None:
    parser = experiment_parser("e107_partb_nk3", "three-lag neural kernel on fGn against the order-3 floor")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"g4": ("grid check, 31 against 61 points", lambda c, o: part_g4(c, o, w)),
             "cells": ("nk3_h32 cells", lambda c, o: part_cells(c, o, w))}
    if args.list_parts:
        print("\n".join(parts)); return
    selected = select_parts(parts, args.only)
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected) if args.only else "all"
    resolved = {"n_sites": D, "t_schedule": list(T_SCHEDULE), "quick": args.quick, "parts": list(selected),
                "overrides": args.set, **cfg}
    write_json(out / f"params_{tag}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(cfg, out)


if __name__ == "__main__":
    main()
