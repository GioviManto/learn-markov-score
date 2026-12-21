#!/usr/bin/env python
"""E135: three fits of the neural kernel on fGn near H = 1/2 (clean ML, EM at instrument noise, EM with diffusion noise).

Parts
-----
exact   no data. Within Gaussian first-order chains (first site N(0, 1), a_{k+1} = rho a_k + s eps), each fit's target
        and its floor under E83's pooled relative risk (E133's functions):
            direct          rho = C(1), s^2 = 1 - rho^2                                   (ML on clean windows)
            instrument_s2   argmin KL(N(0, Sigma_H + s2 I) || N(0, P + s2 I))            (EM at instrument noise s2)
            diffusion       argmin sum_t KL(N(0, Q_t) || N(0, P_t))                         (E133's)      -> exact.csv
cells   E129's fGn data, kernel, initialisation, ladder and selection. Fits: direct (E129's, refitted: gate G1) and
        instrument_0.1, instrument_0.3 (EM through BP on the windows observed once as y = a + sigma xi, one group at
        the known sigma, E88's convention a0 y, a0 = 1/sqrt(1 + sigma^2)). E129's diffusion fit is not refitted: the
        reader takes it from E129's frozen rows. Test risk on E83's test bundle, and the fitted chain's lag-1 and
        lag-2 correlations from the kernel's invariant law on the grid.                                -> e135.csv

PREDECLARED in experiments/registry/E135.json (G1-G3, P1-P4, D1-D3) before this file was written.

    PYTHONPATH=src python experiments/e135_three_fits.py --quick --output-dir outputs/E135_quick --workers 2
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e58_clean_kernel as e58  # noqa: E402
import e83_fgn as e83  # noqa: E402
import e129_marc_benchmarks as e129  # noqa: E402
import e133_fit_targets as e133  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402
from markov_score.em import clean_statistics, fit_em  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

T_SCHEDULE = e83.T_SCHEDULE
N_SITES = e83.N_SITES
SIGMA2 = (0.1, 0.3)
FITS = ("direct",) + tuple(f"instrument_{s}" for s in SIGMA2)

SETTINGS = dict(e129.SETTINGS, hurst=(0.4, 0.45, 0.5, 0.55, 0.6), n_fgn=2048, seeds=tuple(range(8)), sigma2=SIGMA2)
QUICK = dict(e129.QUICK, hurst=(0.6,), seeds=(0,))


# ============================================================================================ exact

def instrument_target(S: np.ndarray, s2: float, rho0: float, s0: float) -> tuple[float, float]:
    from scipy.optimize import minimize
    eye = np.eye(len(S))

    def f(p):
        return e133.kl_gauss(S + s2 * eye, e133.chain_cov(p[0], abs(p[1]), len(S)) + s2 * eye)

    res = minimize(f, [rho0, s0], method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-13, maxiter=8000))
    return float(res.x[0]), float(abs(res.x[1]))


def exact_row(H: float, sigma2=SIGMA2) -> dict:
    S = e83.fgn_cov(float(H))
    c1 = float(S[0, 1])
    targets = {"direct": (c1, float(np.sqrt(1.0 - c1 * c1)))}
    for s2 in sigma2:
        targets[f"instrument_{s2}"] = instrument_target(S, float(s2), *targets["direct"])
    targets["diffusion"] = e133.diffusion_target(S, *targets["direct"])[:2]
    row = dict(hurst=float(H), c1=c1, c2=float(S[0, 2]))
    for name, (r, s) in targets.items():
        row[f"rho_{name}"], row[f"s_{name}"] = r, s
        row[f"floor_{name}"] = e133.floor(S, e133.chain_cov(r, s))
    return row


def part_exact(cfg, out) -> None:
    rows = [exact_row(H, cfg["sigma2"]) for H in cfg["hurst"]]
    for r in rows:
        print(f"  [E135 exact] H={r['hurst']:.2f} " + "  ".join(
            f"{f}: rho {r[f'rho_{f}']:+.4f} floor {r[f'floor_{f}']:.4f}" for f in FITS + ("diffusion",)), flush=True)
    write_csv(Path(out) / "exact.csv", rows)


# ============================================================================================ cells

def instrument_groups(A: np.ndarray, H: float, seed: int, s2: float):
    """The windows observed once as y = a + sigma xi, one EM group at the known sigma (E88's em_groups convention)."""
    Y = A + np.sqrt(s2) * rng_for("e135-instrument", H, seed, s2).standard_normal(A.shape)
    a0 = 1.0 / np.sqrt(1.0 + s2)
    return [(a0 * Y, a0, 1.0 - a0 * a0)]


def chain_correlations(kernel, grid, w) -> tuple[float, float]:
    """Lag-1 and lag-2 correlations of the kernel's stationary chain on the grid (K[i, j] = k(a_i | a_j))."""
    from markov_score.stationary import invariant_log_density_eig
    pi = np.exp(invariant_log_density_eig(kernel, grid, w).log_density)
    pi = pi / np.sum(pi * w)
    K = np.exp(kernel.log_transition_matrix(grid))
    m = float(np.sum(grid * pi * w))
    v = float(np.sum((grid - m) ** 2 * pi * w))
    g = (grid - m) * w
    K2 = K @ (w[:, None] * K)
    return float(g @ K @ (g * pi) / v), float(g @ K2 @ (g * pi) / v)


def _cell(args):
    cfg, H, seed, fit = args
    n = int(cfg["n_fgn"])
    base = dict(family="fgn", hurst=H, seed=seed, n=n, fit=fit)
    try:
        val, test = e83.bundle(cfg, "val", H, seed), e83.bundle(cfg, "test", H, seed)
        base.update(val_bundle=e129.e03._bundle_hash(val), test_bundle=e129.e03._bundle_hash(test))
        A = e83.sample(H, rng_for("e83-train", H, seed, n), n)
        grid, w = make_grid(cfg["e_half_width"], int(cfg["e_grid_size"]))
        ck = tuple(int(c) for c in cfg["energy_ladder"])
        k0 = e129.energy0(cfg, "e129-energy-init", H, seed)
        t0 = time.time()
        if fit == "direct":
            saved, _ = e58.fit_clean_ladder(k0, grid, clean_statistics(grid, A), set(ck))
        else:
            s2 = float(fit.split("_")[1])
            _, _, saved = fit_em(k0, grid, w, instrument_groups(A, H, seed, s2), n_iters=max(ck), tol=1e-12,
                                 checkpoints=set(ck))
        best, best_v, curve = e129.select(saved, lambda k: e129._risk(k.log_transition_matrix(grid), grid, w, val))
        kb, info = e129.fit_info(saved, best, best_v, curve, t0)
        try:
            c1, c2 = chain_correlations(kb, grid, w)
        except (RuntimeError, FloatingPointError, ValueError):
            c1, c2 = np.nan, np.nan
        row = {**base, "failed": 0, **info, "test_risk": e129._risk(kb.log_transition_matrix(grid), grid, w, test),
               "c1_fit": c1, "c2_fit": c2}
        print(f"  [E135] H={H} s={seed} {fit:15s} test={row['test_risk']:.5f} C1={c1:+.4f} ck={best} "
              f"({time.time() - t0:.0f}s)", flush=True)
        return [row]
    except FloatingPointError as exc:
        print(f"  [E135] H={H} s={seed} {fit} FAILED: {exc}", flush=True)
        return [{**base, "failed": 1, "error": str(exc)}]


def part_cells(cfg, out, workers) -> None:
    fits = tuple(f"instrument_{s}" for s in cfg["sigma2"]) + ("direct",)          # EM (slow) first
    cells = [(cfg, float(H), int(s), f) for f in fits for H in cfg["hurst"] for s in cfg["seeds"]]
    print(f"  cells: {len(cells)}", flush=True)
    write_csv(Path(out) / "e135.csv", run_cells(cells, _cell, workers, out, "e135.csv",
                                                key=lambda c: f"H{c[1]}_s{c[2]}_{c[3]}"))


def main() -> None:
    parser = experiment_parser("e135_three_fits", "Three fits of the neural kernel on fGn near H = 1/2")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"exact": ("Gaussian targets and floors", part_exact),
             "cells": ("direct and instrument fits", lambda c, o: part_cells(c, o, w))}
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
