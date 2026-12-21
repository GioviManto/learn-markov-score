#!/usr/bin/env python
"""E136: the best linear global correction of the first-order kernel on fGn near H = 1/2, fitted by least squares.

For Gaussian data the exact correction to a Gaussian chain's noise prediction is linear in the window,
sqrt(Delta) (Q_t^-1 - P_t^-1) x. So the correction is fitted in closed form (no optimiser), at each of the twelve levels:

    x = alpha a + sqrt(Delta) z     (each training window a noised K times)
    eps_BP(x, t) = (x - alpha m_BP(x, t)) / sqrt(Delta)            (the kernel's noise prediction)
    target: the residual z - eps_BP
    filter  r_k = sum_{|j| <= R} w_j(t) x_{k+j}   (zero outside the window; one filter shared by every site)
    matrix  r   = W(t) x                           (a full 32 x 32 matrix)

and the corrected posterior mean is m_BP - (sqrt(Delta) / alpha) r. Between levels (generation only) w and W are
interpolated linearly in log t and clamped outside [0.05, 3] (E132's convention).

Parts
-----
exact   no data: for each H and each fit's Gaussian target chain (direct, diffusion), the floor of the chain, of the
        chain plus the best filter, and of the chain plus the best matrix (zero).                       -> exact.csv
cells   E129's frozen direct and diffusion kernels (outputs/E136_inputs/e129_fgn_fits.csv), E83's training windows and
        test bundle: test risk of kernel, filter and matrix; generation with E129's diffusion sampler, the same
        random stream for the three arms; C(r). Filters and matrices in mats/.                            -> e136.csv

PREDECLARED in experiments/registry/E136.json (G1-G3, P1-P4, D1-D3) before this file was written.

    PYTHONPATH=src python experiments/e136_least_squares_correction.py --quick --output-dir outputs/E136_quick
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dwell_stats as ds  # noqa: E402
import e83_fgn as e83  # noqa: E402
import e109_generation_paper as e109  # noqa: E402
import e129_marc_benchmarks as e129  # noqa: E402
import e133_fit_targets as e133  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score.bp_grid import grid_bp_batch, make_grid  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "outputs" / "E136_inputs" / "e129_fgn_fits.csv"
T_SCHEDULE = tuple(float(t) for t in e83.T_SCHEDULE)
N_SITES = e83.N_SITES
ARMS = ("kernel", "filter", "matrix")

SETTINGS = dict(e129.SETTINGS, hurst=(0.4, 0.45, 0.5, 0.55, 0.6), n_fgn=2048, seeds=tuple(range(8)),
                fits=("direct", "diffusion"), n_draws=8, radius=31, n_seq=1024, seq_len=N_SITES, acf_lags=16)
QUICK = dict(hurst=(0.6,), seeds=(0,), fits=("direct",), n_draws=1, n_seq=16, gen_steps=10, n_val=64, n_test=64)


# ============================================================================================ linear algebra

def shifts(L: int, R: int) -> list[np.ndarray]:
    """B_j with (B_j x)_k = x_{k+j}, j = -R ... R (zero outside the window)."""
    return [np.eye(L, k=j) for j in range(-R, R + 1)]


def apply_filter(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    R = (len(w) - 1) // 2
    Xp = np.pad(X, ((0, 0), (R, R)))
    return np.stack([Xp[:, k:k + 2 * R + 1] @ w for k in range(X.shape[1])], axis=1)


def fit_filter(X: np.ndarray, Y: np.ndarray, R: int) -> np.ndarray:
    """Least squares for Y[:, k] = sum_j w_j X[:, k + j], pooled over the sites k."""
    Xp = np.pad(X, ((0, 0), (R, R)))
    G = np.zeros((2 * R + 1, 2 * R + 1))
    b = np.zeros(2 * R + 1)
    for k in range(X.shape[1]):
        F = Xp[:, k:k + 2 * R + 1]
        G += F.T @ F
        b += F.T @ Y[:, k]
    return np.linalg.solve(G, b)


def fit_matrix(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Least squares for Y = X W^T (one regression per output site)."""
    return np.linalg.solve(X.T @ X, X.T @ Y).T


# The target z - eps_BP is mostly the unpredictable part of z, so a Monte Carlo average of z x^T swamps the 32 x 32
# matrix with noise. z is independent of the clean window, so E[z x^T] = sqrt(Delta) I exactly; the normal equations
# below use that exact term (amendment of 21 Dec 2026, before any run) and estimate only E[x x^T] and E[eps_BP x^T].

def fit_matrix_exact_z(X: np.ndarray, eps: np.ndarray, sqrt_de: float) -> np.ndarray:
    """W solving W E[x x^T] = sqrt(Delta) I - E[eps_BP x^T]."""
    N = len(X)
    return np.linalg.solve(X.T @ X / N, (sqrt_de * np.eye(X.shape[1]) - eps.T @ X / N).T).T


def fit_filter_exact_z(X: np.ndarray, eps: np.ndarray, sqrt_de: float, R: int) -> np.ndarray:
    """The filter's normal equations with E[x_{k+j} z_k] = sqrt(Delta) [j = 0] in place of its Monte Carlo average."""
    N, L = X.shape
    Xp = np.pad(X, ((0, 0), (R, R)))
    G = np.zeros((2 * R + 1, 2 * R + 1))
    b = np.zeros(2 * R + 1)
    for k in range(L):
        F = Xp[:, k:k + 2 * R + 1]
        G += F.T @ F
        b -= F.T @ eps[:, k]
    b[R] += L * N * sqrt_de
    return np.linalg.solve(G, b)


def level_weights(t: float, levels=T_SCHEDULE) -> tuple[int, int, float]:
    """Bracketing levels and the linear weight in log t, clamped outside [min, max]."""
    lt, lv = np.log(np.clip(t, min(levels), max(levels))), np.log(np.asarray(levels))
    i = int(np.clip(np.searchsorted(lv, lt) - 1, 0, len(lv) - 2))
    f = float(np.clip((lt - lv[i]) / (lv[i + 1] - lv[i]), 0.0, 1.0))
    return i, i + 1, f


# ============================================================================================ exact

def corrected_floor(S: np.ndarray, P: np.ndarray, kind: str, R: int = 31) -> float:
    """E83's pooled relative risk of the Gaussian chain P (kernel), plus the best filter or the best matrix."""
    L = len(S)
    B = shifts(L, R) if kind == "filter" else None
    num = den = 0.0
    for t in T_SCHEDULE:
        de = 1.0 - np.exp(-2.0 * t)
        Q, Pn = e133.noised(S, t), e133.noised(P, t)
        Qi, Pi = np.linalg.inv(Q), np.linalg.inv(Pn)
        D = np.sqrt(de) * (Qi - Pi)                       # exact correction in noise units
        if kind == "kernel":
            T = np.zeros_like(D)
        elif kind == "matrix":
            T = D
        else:
            G = np.array([[np.trace(Bi @ Q @ Bj.T) for Bj in B] for Bi in B])
            b = np.array([np.trace(D @ Q @ Bi.T) for Bi in B])
            w = np.linalg.solve(G, b)
            T = sum(wi * Bi for wi, Bi in zip(w, B))
        E = T - D
        num += float(np.trace(E @ Q @ E.T)) / de
        den += float(np.trace(Qi))
    return float(np.sqrt(num / den))


def part_exact(cfg, out) -> None:
    rows = []
    R = int(cfg["radius"])
    for H in cfg["hurst"]:
        S = e83.fgn_cov(float(H))
        c1 = float(S[0, 1])
        targets = {"direct": (c1, float(np.sqrt(1.0 - c1 * c1)))}
        targets["diffusion"] = e133.diffusion_target(S, *targets["direct"])[:2]
        for fit, (r, s) in targets.items():
            P = e133.chain_cov(r, s, len(S))
            row = dict(hurst=float(H), fit=fit, rho=r, s=s, **{f"floor_{k}": corrected_floor(S, P, k, R) for k in ARMS})
            rows.append(row)
            print(f"  [E136 exact] H={H:.2f} {fit:9s} floors kernel {row['floor_kernel']:.4f} filter "
                  f"{row['floor_filter']:.4f} matrix {row['floor_matrix']:.1e}", flush=True)
    write_csv(Path(out) / "exact.csv", rows)


# ============================================================================================ cells

def load_kernel(cfg, H: float, seed: int, fit: str):
    from markov_score.energy_kernel import NeuralEnergyKernel
    csv.field_size_limit(sys.maxsize)
    with INPUTS.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if float(r["hurst"]) == H and int(r["seed"]) == seed
                and r["fit"] == fit and int(r["n"]) == int(cfg["n_fgn"])]
    if len(rows) != 1:
        raise SystemExit(f"E136_inputs has {len(rows)} E129 rows for H={H} seed={seed} fit={fit}")
    r = rows[0]
    kern = NeuralEnergyKernel.from_theta([float(x) for x in r["theta"].split(";")], int(cfg["energy_hidden"]),
                                         float(cfg["e_half_width"]))
    return kern, float(r["test_risk"])


def fit_corrections(cfg, lk, grid, w, A, H, seed, fit):
    K, R = int(cfg["n_draws"]), int(cfg["radius"])
    filt, mats = [], []
    for t in T_SCHEDULE:
        al, de = alpha_delta(t)
        rng = rng_for("e136-ls", H, seed, fit, t)
        Z = rng.standard_normal((K,) + A.shape).reshape(-1, A.shape[1])
        X = al * np.tile(A, (K, 1)) + np.sqrt(de) * Z
        m = grid_bp_batch(grid, w, lk, X, al, de)[0]
        eps = (X - al * m) / np.sqrt(de)                    # eps_BP; the target is z - eps_BP
        filt.append(fit_filter_exact_z(X, eps, np.sqrt(de), R))
        mats.append(fit_matrix_exact_z(X, eps, np.sqrt(de)))
    return np.array(filt), np.array(mats)


def corrected_pm(grid, w, lk, arm, filt, mats):
    def pm(X, t):
        al, de = alpha_delta(t)
        m = grid_bp_batch(grid, w, lk, X, al, de)[0]
        if arm == "kernel":
            return m
        i, j, f = level_weights(t)
        if arm == "filter":
            r = apply_filter(X, (1 - f) * filt[i] + f * filt[j])
        else:
            r = X @ ((1 - f) * mats[i] + f * mats[j]).T
        return m - (np.sqrt(de) / al) * r
    return pm


def risk(pm, bundle) -> tuple[float, list[float]]:
    pairs = [e129.e03._sq(pm(X, t), m_ref, X, t, e129.e03.REGIONS["all"]) for t, (X, m_ref) in bundle.items()]
    return e129.e03._risk(pairs), [float(np.sqrt(a / b)) if b > 0 else float("nan") for a, b in pairs]


def _cell(args):
    cfg, H, seed, fit, out = args
    n = int(cfg["n_fgn"])
    base = dict(family="fgn", hurst=H, seed=seed, n=n, fit=fit)
    try:
        t0 = time.time()
        kern, frozen = load_kernel(cfg, H, seed, fit)
        grid, w = make_grid(cfg["e_half_width"], int(cfg["e_grid_size"]))
        lk = kern.log_transition_matrix(grid)
        test = e83.bundle(cfg, "test", H, seed)
        A = e83.sample(H, rng_for("e83-train", H, seed, n), n)
        filt, mats = fit_corrections(cfg, lk, grid, w, A, H, seed, fit)
        fit_wall = time.time() - t0
        key = f"H{H:.2f}_s{seed}_{fit}"
        np.savez_compressed(ensure_dir(Path(out) / "mats") / f"{key}.npz", filter=filt, matrix=mats,
                            levels=np.array(T_SCHEDULE))
        rows = []
        for arm in ARMS:
            pm = corrected_pm(grid, w, lk, arm, filt, mats)
            r, per = risk(pm, test)
            t1 = time.time()
            Y = e109.generate(pm, (int(cfg["n_seq"]), int(cfg["seq_len"])), e129.ladder(cfg),
                              rng_for("e136-gen", H, seed, fit))
            rows.append({**base, "arm": arm, "failed": 0, "test_risk": r, "frozen_test_risk": frozen,
                         "risk_levels": ";".join(f"{v:.6f}" for v in per), "fit_wall": fit_wall,
                         "gen_wall": time.time() - t1, "gen_var": float(Y.var()), "gen_mean": float(Y.mean()),
                         "gen_acf": ";".join(f"{v:.6f}" for v in ds.acf(Y, int(cfg["acf_lags"]))),
                         "radius": int(cfg["radius"]), "n_draws": int(cfg["n_draws"]),
                         "filter": ";".join(f"{v:.8g}" for v in filt.ravel()) if arm == "filter" else ""})
        print(f"  [E136] {key}: " + "  ".join(f"{x['arm']} {x['test_risk']:.5f}" for x in rows)
              + f"  (frozen {frozen:.5f}, {time.time() - t0:.0f}s)", flush=True)
        return rows
    except FloatingPointError as exc:
        print(f"  [E136] H={H} s={seed} {fit} FAILED: {exc}", flush=True)
        return [{**base, "arm": a, "failed": 1, "error": str(exc)} for a in ARMS]


def part_cells(cfg, out, workers) -> None:
    cells = [(cfg, float(H), int(s), f, str(out)) for f in cfg["fits"] for H in cfg["hurst"] for s in cfg["seeds"]]
    print(f"  cells: {len(cells)}", flush=True)
    write_csv(Path(out) / "e136.csv", run_cells(cells, _cell, workers, out, "e136.csv",
                                                key=lambda c: f"H{c[1]}_s{c[2]}_{c[3]}"))


def main() -> None:
    parser = experiment_parser("e136_least_squares_correction", "Least-squares linear corrections on fGn near 1/2")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"exact": ("Gaussian floors with and without the corrections", part_exact),
             "cells": ("least-squares corrections of E129's kernels", lambda c, o: part_cells(c, o, w))}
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
