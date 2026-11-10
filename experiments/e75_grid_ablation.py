#!/usr/bin/env python
"""E75 — the grid ablation: how coarse can BP's grid be, for kernels from smooth to spiky?

The user's question (10 Nov 2026). Six chains at lag-one correlation 0.85 and variance 1 (a_1 ~ N(0, 1), L = 32):
gauss, bimodal (two-moded innovation), student (nu 4), laplace (a kink), uniform (two jumps) and spiky (a comb of five
Gaussian spikes of sd 0.04, priors.CombAR1). The reference is BP with the true kernel on half-width 12 and spacing 0.01
(2401 points); gate G1 recomputes it at spacing 0.005 on seed 0.

Parts
-----
bundles    per (kernel, seed): 128 test chains at the fifteen levels (E03's twelve + 0.005, 0.01, 0.02) and 512
           validation chains at the twelve, with the reference means, cached under bundles/; G1 for seed 0
oracle     BP with the TRUE kernel on half-width 8 at every N_g of the ladder, and at spacing 0.04 for every half-width
           of the half-width ladder -> oracle.csv (column `part`: oracle / halfwidth), one row per level
learned    the neural energy kernel (width 16, fresh_on_reject) by clean-data ML on N = 2048 chains, fitted ON each
           grid N_g in (51, 101, 201, 401), its checkpoint chosen by pooled validation risk -> learned.csv
timing     single-thread BP time per sequence for all twelve levels at every N_g of the ladder -> timing.csv
           (descriptive on a laptop; the citable run is the exclusive-node job e75-timing)

PREDECLARED in experiments/registry/E75.json (P1-P6, D1-D4) before this file was written.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from frozen_config import FROZEN  # noqa: E402

from markov_score.bp_grid import grid_bp_batch, make_grid  # noqa: E402
from markov_score.em import clean_statistics  # noqa: E402
from markov_score.energy_kernel import NeuralEnergyKernel  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.priors import CombAR1, GaussianAR1, GaussianMixtureAR1, LaplaceAR1, StudentTAR1, UniformAR1  # noqa: E402
from markov_score.stationary import invariant_log_density_eig  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

N_SITES, RHO = FROZEN.n_sites, 0.85
TWELVE = tuple(FROZEN.t_grid)
LEVELS = (0.005, 0.01, 0.02) + TWELVE
KERNELS = {"gauss": GaussianAR1(RHO), "bimodal": GaussianMixtureAR1(RHO, kappa=0.6), "student": StudentTAR1(RHO, nu=4.0),
           "laplace": LaplaceAR1(RHO), "uniform": UniformAR1(RHO), "spiky": CombAR1(RHO)}

SETTINGS = {
    "kernels": tuple(KERNELS), "seeds": (0, 1, 2, 3), "n_test": 128, "n_val": 512, "n_train": 2048,
    "ref_half": 12.0, "ref_spacing": 0.01, "gate_spacing": 0.005,
    "half_width": 8.0, "ladder": (21, 31, 41, 51, 71, 101, 151, 201, 301, 401, 601, 801, 1201),
    "hw_spacing": 0.04, "hw_ladder": (3.0, 4.0, 5.0, 6.0, 8.0, 12.0),
    "learned_grids": (51, 101, 201, 401), "fit_ladder": (10, 20, 40, 80, 160, 300, 600, 1000),
    "energy_hidden": 16, "energy_lr": 1e-2, "energy_inner": 10,
    "timing_batch": 512, "timing_repeats": 3, "chunk": 64,
}
QUICK = {"kernels": ("gauss", "spiky"), "seeds": (0,), "n_test": 16, "n_val": 32, "n_train": 64,
         "ref_spacing": 0.04, "gate_spacing": 0.02, "ladder": (21, 51, 101), "hw_ladder": (4.0, 8.0),
         "learned_grids": (51,), "fit_ladder": (2, 4), "energy_hidden": 8, "timing_batch": 32, "timing_repeats": 1}


def log_normal(grid):
    return -0.5 * grid**2 - 0.5 * np.log(2 * np.pi)


def grid_of(half, spacing):
    return make_grid(half, int(round(2 * half / spacing)) + 1)


def bp_means(kernel_log_k, grid, w, X, t, log_mu, chunk):
    al, de = alpha_delta(t)
    return grid_bp_batch(grid, w, kernel_log_k, X, al, de, log_mu=log_mu, chunk=chunk)[0]


def score(m, X, t):
    al, de = alpha_delta(t)
    return (al * m - X) / de


# ---------------------------------------------------------------------------------------- bundles

def _bundle_path(out, kernel, seed):
    return Path(out) / "bundles" / f"{kernel}_s{seed}.npz"


def _bundle_cell(args):
    cfg, out, name, seed = args
    prior, t0 = KERNELS[name], time.perf_counter()
    rng = rng_for("e75-chains", name, seed)
    grid, w = grid_of(cfg["ref_half"], cfg["ref_spacing"])
    lk = prior.log_transition_matrix(grid)
    data, gate = {}, np.nan
    for kind, n, levels in (("test", cfg["n_test"], LEVELS), ("val", cfg["n_val"], TWELVE)):
        A = np.stack([prior.sample(rng, N_SITES) for _ in range(n)])
        for i, t in enumerate(levels):
            al, de = alpha_delta(t)
            X = al * A + np.sqrt(de) * rng.standard_normal(A.shape)
            data[f"{kind}_X_{i}"] = X
            data[f"{kind}_m_{i}"] = bp_means(lk, grid, w, X, t, log_normal(grid), cfg["chunk"])
    if seed == cfg["seeds"][0]:
        g2, w2 = grid_of(cfg["ref_half"], cfg["gate_spacing"])
        lk2, num, den = prior.log_transition_matrix(g2), 0.0, 0.0
        for i, t in enumerate(LEVELS):
            X = data[f"test_X_{i}"]
            s_ref, s_fine = score(data[f"test_m_{i}"], X, t), score(bp_means(lk2, g2, w2, X, t, log_normal(g2), cfg["chunk"]), X, t)
            num += float(((s_ref - s_fine) ** 2).sum()); den += float((s_fine**2).sum())
        gate = float(np.sqrt(num / den))
    p = _bundle_path(out, name, seed)
    ensure_dir(p.parent)
    np.savez(p.with_suffix(".tmp.npz"), **data)
    p.with_suffix(".tmp.npz").replace(p)
    print(f"  [E75 bundle] {name} seed={seed} {time.perf_counter() - t0:.0f} s"
          + ("" if np.isnan(gate) else f" G1={gate:.2e}"), flush=True)
    return [{"kernel": name, "seed": seed, "g1_rel": gate, "seconds": time.perf_counter() - t0}]


def load_bundle(out, name, seed):
    z = np.load(_bundle_path(out, name, seed))
    test = {t: (z[f"test_X_{i}"], z[f"test_m_{i}"]) for i, t in enumerate(LEVELS)}
    val = {t: (z[f"val_X_{i}"], z[f"val_m_{i}"]) for i, t in enumerate(TWELVE)}
    return test, val


def _errors(log_k, grid, w, log_mu, bundle, chunk):
    """Score error per level. BP that loses all posterior mass (a kernel with jumps on a grid too coarse to see its
    support) is a FAILED row (risk NaN, failed = 1), which the reader counts against every prediction (amendment 1)."""
    rows = []
    for t, (X, m_ref) in bundle.items():
        s_ref = score(m_ref, X, t)
        r = float((s_ref**2).sum())
        try:
            s = score(bp_means(log_k, grid, w, X, t, log_mu, chunk), X, t)
        except FloatingPointError as exc:
            rows.append({"t": t, "sq_err": np.nan, "sq_ref": r, "risk_level": np.nan, "failed": 1, "error": str(exc)})
            continue
        e = float(((s - s_ref) ** 2).sum())
        rows.append({"t": t, "sq_err": e, "sq_ref": r, "risk_level": float(np.sqrt(e / r)), "failed": 0, "error": ""})
    return rows


# ---------------------------------------------------------------------------------------- oracle and half-width

def _oracle_cell(args):
    cfg, out, name, seed = args
    prior, (test, _) = KERNELS[name], load_bundle(out, name, seed)
    rows = []
    for n in cfg["ladder"]:
        grid, w = make_grid(cfg["half_width"], n)
        for r in _errors(prior.log_transition_matrix(grid), grid, w, log_normal(grid), test, cfg["chunk"]):
            rows.append({"part": "oracle", "kernel": name, "seed": seed, "n_grid": n, "half_width": cfg["half_width"], **r})
    for hw in cfg["hw_ladder"]:
        grid, w = grid_of(hw, cfg["hw_spacing"])
        for r in _errors(prior.log_transition_matrix(grid), grid, w, log_normal(grid), test, cfg["chunk"]):
            rows.append({"part": "halfwidth", "kernel": name, "seed": seed, "n_grid": len(grid), "half_width": hw, **r})
    print(f"  [E75 oracle] {name} seed={seed} done", flush=True)
    return rows


# ---------------------------------------------------------------------------------------- learned

def _initial_law(kernel, grid, w):
    try:
        return invariant_log_density_eig(kernel, grid, w).log_density, 0
    except (FloatingPointError, RuntimeError, ValueError):
        return log_normal(grid), 1


def _pooled(rows):
    return float(np.sqrt(sum(r["sq_err"] for r in rows) / sum(r["sq_ref"] for r in rows)))


def _learned_cell(args):
    cfg, out, name, seed, n = args
    import torch
    torch.set_num_threads(1)
    prior, (test, val) = KERNELS[name], load_bundle(out, name, seed)
    grid, w = make_grid(cfg["half_width"], n)
    rng = rng_for("e75-train", name, seed)
    A = np.stack([prior.sample(rng, N_SITES) for _ in range(cfg["n_train"])])
    stats = clean_statistics(grid, A)
    kernel = NeuralEnergyKernel.init(hidden=cfg["energy_hidden"], seed=int(rng_for("e75-init", name, seed, n).integers(2**31)),
                                     half_width=cfg["half_width"], lr=cfg["energy_lr"], n_inner=cfg["energy_inner"],
                                     fresh_on_reject=True)
    ladder, saved, t0 = set(cfg["fit_ladder"]), {}, time.perf_counter()
    for it in range(max(ladder) + 1):
        if it in ladder:
            saved[it] = kernel
        if it < max(ladder):
            kernel = kernel.m_step(stats, grid)
    wall = time.perf_counter() - t0
    curve, fallbacks = {}, 0
    for it, k in saved.items():
        lk = k.log_transition_matrix(grid)
        mu, fb = _initial_law(k, grid, w)
        fallbacks += fb
        v = _pooled(_errors(lk, grid, w, mu, val, cfg["chunk"]))
        curve[it] = v if np.isfinite(v) else np.inf          # a checkpoint whose BP failed cannot be selected
    best = min(curve, key=curve.get)
    k = saved[best]
    mu, fb = _initial_law(k, grid, w)
    rows = _errors(k.log_transition_matrix(grid), grid, w, mu, test, cfg["chunk"])
    info = {"part": "learned", "kernel": name, "seed": seed, "n_grid": n, "half_width": cfg["half_width"],
            "checkpoint": best, "at_cap": int(best == max(ladder)), "wall": wall, "val_risk": curve[best],
            "val_curve": ";".join(f"{c}:{v:.5f}" for c, v in sorted(curve.items())), "mu_fallbacks": fallbacks + fb,
            "test_pooled_twelve": _pooled([r for r in rows if r["t"] in TWELVE])}
    print(f"  [E75 learned] {name} seed={seed} N_g={n:4d} pooled={info['test_pooled_twelve']:.4f} ck={best} "
          f"{wall:.0f} s", flush=True)
    return [{**info, **r} for r in rows]


# ---------------------------------------------------------------------------------------- timing

def part_timing(cfg, out, workers):
    from threadpoolctl import threadpool_limits
    rows = []
    with threadpool_limits(1):
        prior = KERNELS["laplace"]
        rng = rng_for("e75-timing")
        A = np.stack([prior.sample(rng, N_SITES) for _ in range(cfg["timing_batch"])])
        Xs = [(t, alpha_delta(t)[0] * A + np.sqrt(alpha_delta(t)[1]) * rng_for("e75-timing-noise", t).standard_normal(A.shape))
              for t in TWELVE]
        for n in cfg["ladder"]:
            grid, w = make_grid(cfg["half_width"], n)
            lk = prior.log_transition_matrix(grid)
            best = np.inf
            for _ in range(cfg["timing_repeats"]):
                t0 = time.perf_counter()
                for t, X in Xs:
                    bp_means(lk, grid, w, X, t, log_normal(grid), cfg["timing_batch"])
                best = min(best, time.perf_counter() - t0)
            rows.append({"n_grid": n, "batch": cfg["timing_batch"], "seconds_all_levels": best,
                         "ms_per_sequence_all_levels": 1e3 * best / cfg["timing_batch"]})
            print(f"  [E75 timing] N_g={n:5d} {rows[-1]['ms_per_sequence_all_levels']:.3f} ms per sequence (12 levels)", flush=True)
    write_csv(Path(out) / "timing.csv", rows)


# ---------------------------------------------------------------------------------------- parts

def part_bundles(cfg, out, workers):
    cells = [(cfg, str(out), k, s) for k in cfg["kernels"] for s in cfg["seeds"] if not _bundle_path(out, k, s).exists()]
    write_csv(Path(out) / "bundles.csv", run_cells(cells, _bundle_cell, workers, out, "bundles.csv",
                                                   key=lambda c: f"{c[2]}_s{c[3]}"))


def part_oracle(cfg, out, workers):
    cells = [(cfg, str(out), k, s) for k in cfg["kernels"] for s in cfg["seeds"]]
    write_csv(Path(out) / "oracle.csv", run_cells(cells, _oracle_cell, workers, out, "oracle.csv",
                                                  key=lambda c: f"{c[2]}_s{c[3]}"))


def part_learned(cfg, out, workers):
    cells = [(cfg, str(out), k, s, n) for n in sorted(cfg["learned_grids"], reverse=True) for k in cfg["kernels"]
             for s in cfg["seeds"]]
    write_csv(Path(out) / "learned.csv", run_cells(cells, _learned_cell, workers, out, "learned.csv",
                                                   key=lambda c: f"{c[2]}_s{c[3]}_n{c[4]}"))


def main() -> None:
    parser = experiment_parser("e75_grid_ablation", "BP's grid against score error and time, smooth to spiky kernels")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"bundles": ("test and validation chains with the reference", lambda c, o: part_bundles(c, o, w)),
             "oracle": ("BP with the true kernel against N_g and half-width", lambda c, o: part_oracle(c, o, w)),
             "learned": ("the neural kernel fitted on coarse grids", lambda c, o: part_learned(c, o, w)),
             "timing": ("single-thread BP time per sequence", lambda c, o: part_timing(c, o, w))}
    if args.list_parts:
        print("\n".join(parts)); return
    selected = select_parts(parts, args.only)
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected) if args.only else "all"
    resolved = {"n_sites": N_SITES, "levels": list(LEVELS), "quick": args.quick, "parts": list(selected),
                "overrides": args.set, **cfg}
    write_json(out / f"params_{tag}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(cfg, out)


if __name__ == "__main__":
    main()
