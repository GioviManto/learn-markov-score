#!/usr/bin/env python
"""E137: other closed-form global corrections of the first-order kernel on fGn near H = 1/2.

Same kernels, windows, noise and random streams as E136 (so x and eps_BP are E136's), same target z - eps_BP, and
every fit replaces the average of z times a feature by its exact value (Stein: E[z_k phi(x)] = sqrt(Delta) E[d phi /
d x_k]). At each of the twelve levels:

    filter        r_k = sum_{|j| <= 31} w_j x_{k+j}           (E136's free filter, 63 taps)
    r2 ... r16    the same with |j| <= R                      (how far the correction must reach)
    power         w_0, w_1 = w_-1, and A |j|^-beta for 2 <= |j| <= 31     (four numbers: beta from a grid)
    gauss         the same with the tail A exp(-j^2 / 2 ell^2)            (four numbers: ell from a grid)
    poly          the free filter plus every product of 2 and 3 of x_{k-2} ... x_{k+2} (50 products)

Every linear arm comes from the free filter's normal equations (G, b): a radius-R filter solves a sub-block, and a
shape filter w = c^T T_p solves (T_p G T_p^T) c = T_p b. The shape parameter is chosen per level by the largest gain
b_p^T G_p^-1 b_p on the training windows. Between levels the coefficients are interpolated linearly in log t and
clamped outside [0.05, 3] (E136's convention).

Parts
-----
exact   no data: floors of the kernel, the free filters of radius 2 ... 31 and the power and Gaussian tails, for each H
        and each fit's Gaussian target chain (direct, diffusion).                                       -> exact.csv
cells   E129's direct and diffusion kernels: test risk of the nine arms; generation (power, gauss, poly) with E136's
        sampler stream; C(r). Coefficients in coefs/.                                                    -> e137.csv

PREDECLARED in experiments/registry/E137.json (G1-G4, P1-P6, D1-D5) before this file was written.

    PYTHONPATH=src python experiments/e137_global_correctors.py --quick --output-dir outputs/E137_quick
"""
from __future__ import annotations

import itertools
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
import e136_least_squares_correction as e136  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score.bp_grid import grid_bp_batch, make_grid  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

T_SCHEDULE = e136.T_SCHEDULE
N_SITES = e136.N_SITES
RADII = (2, 4, 8, 16)
ARMS = ("kernel", "filter") + tuple(f"r{R}" for R in RADII) + ("power", "gauss", "poly")
GEN_ARMS = ("power", "gauss", "poly")
BETAS = tuple(round(0.4 + 0.1 * i, 1) for i in range(17))
ELLS = (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0)
POLY_RADIUS = 2

SETTINGS = dict(e136.SETTINGS)
QUICK = dict(e136.QUICK)


# ============================================================================================ features

def tail_taps(shape: str, p: float, R: int = 31) -> np.ndarray:
    """(3, 2R + 1): centre, neighbour (both sides) and tail rows of a shape-restricted filter."""
    J = np.arange(-R, R + 1)
    aj = np.abs(J)
    tail = (np.maximum(aj, 1).astype(float) ** -p) if shape == "power" else np.exp(-(J ** 2) / (2.0 * p * p))
    return np.stack([aj == 0, aj == 1, np.where(aj >= 2, tail, 0.0)]).astype(float)


def monomials(q: int = POLY_RADIUS) -> list[tuple[int, ...]]:
    off = range(-q, q + 1)
    return [m for d in (2, 3) for m in itertools.combinations_with_replacement(off, d)]


MONOMIALS = monomials()


def products(X: np.ndarray, ms=MONOMIALS, q: int = POLY_RADIUS) -> tuple[np.ndarray, np.ndarray]:
    """Products phi_m at every site (N, L, M) and their derivatives d phi_m / d x_k at the same site (Stein)."""
    N, L = X.shape
    Xp = np.pad(X, ((0, 0), (q, q)))
    sh = {o: Xp[:, q + o:q + o + L] for o in range(-q, q + 1)}
    phi = np.empty((N, L, len(ms)))
    dphi = np.zeros((N, L, len(ms)))
    for i, m in enumerate(ms):
        phi[:, :, i] = np.prod([sh[o] for o in m], axis=0)
        c = m.count(0)
        if c:
            rest = list(m)
            rest.remove(0)
            dphi[:, :, i] = c * np.prod([sh[o] for o in rest], axis=0)
    return phi, dphi


def apply_poly(X: np.ndarray, v: np.ndarray, R: int = 31) -> np.ndarray:
    phi, _ = products(X)
    return e136.apply_filter(X, v[:2 * R + 1]) + phi @ v[2 * R + 1:]


# ============================================================================================ least squares

def filter_normal_equations(X: np.ndarray, eps: np.ndarray, sqrt_de: float, R: int = 31):
    """E136's fit_filter_exact_z normal equations, returned instead of solved (same arithmetic)."""
    N, L = X.shape
    Xp = np.pad(X, ((0, 0), (R, R)))
    G = np.zeros((2 * R + 1, 2 * R + 1))
    b = np.zeros(2 * R + 1)
    for k in range(L):
        F = Xp[:, k:k + 2 * R + 1]
        G += F.T @ F
        b -= F.T @ eps[:, k]
    b[R] += L * N * sqrt_de
    return G, b


def radius_filter(G: np.ndarray, b: np.ndarray, r: int) -> np.ndarray:
    """The radius-r free filter from the radius-R normal equations, padded back to 2R + 1 taps."""
    R = (len(b) - 1) // 2
    ix = np.arange(R - r, R + r + 1)
    w = np.zeros_like(b)
    w[ix] = np.linalg.solve(G[np.ix_(ix, ix)], b[ix])
    return w


def shape_filter(G: np.ndarray, b: np.ndarray, shape: str, grid) -> tuple[np.ndarray, float]:
    """Best shape-restricted filter: per shape parameter p, solve (T G T^T) c = T b; keep the largest gain b^T c."""
    R = (len(b) - 1) // 2
    best = None
    for p in grid:
        T = tail_taps(shape, p, R)
        c = np.linalg.solve(T @ G @ T.T, T @ b)
        gain = float((T @ b) @ c)
        if best is None or gain > best[0]:
            best = (gain, c @ T, float(p))
    return best[1], best[2]


def fit_poly(X: np.ndarray, eps: np.ndarray, sqrt_de: float, R: int = 31) -> np.ndarray:
    """Free filter plus the products, jointly; z-terms by Stein (sqrt(Delta) times the mean derivative)."""
    N, L = X.shape
    Xp = np.pad(X, ((0, 0), (R, R)))
    phi, dphi = products(X)
    nf = 2 * R + 1 + phi.shape[2]
    G = np.zeros((nf, nf))
    b = np.zeros(nf)
    for k in range(L):
        F = np.hstack([Xp[:, k:k + 2 * R + 1], phi[:, k, :]])
        G += F.T @ F
        b -= F.T @ eps[:, k]
        b[2 * R + 1:] += sqrt_de * dphi[:, k, :].sum(axis=0)
    b[R] += L * N * sqrt_de
    return np.linalg.solve(G, b)


def fit_all(cfg, lk, grid, w, A, H, seed, fit):
    """Every arm's coefficients at every level, from E136's noised windows (same stream)."""
    K, R = int(cfg["n_draws"]), int(cfg["radius"])
    lin = {a: [] for a in ARMS if a not in ("kernel", "poly")}
    poly, params = [], {"power": [], "gauss": []}
    for t in T_SCHEDULE:
        al, de = alpha_delta(t)
        rng = rng_for("e136-ls", H, seed, fit, t)
        Z = rng.standard_normal((K,) + A.shape).reshape(-1, A.shape[1])
        X = al * np.tile(A, (K, 1)) + np.sqrt(de) * Z
        m = grid_bp_batch(grid, w, lk, X, al, de)[0]
        eps = (X - al * m) / np.sqrt(de)
        G, b = filter_normal_equations(X, eps, np.sqrt(de), R)
        lin["filter"].append(np.linalg.solve(G, b))
        for r in RADII:
            lin[f"r{r}"].append(radius_filter(G, b, r))
        for shape, grid_p in (("power", BETAS), ("gauss", ELLS)):
            ws, p = shape_filter(G, b, shape, grid_p)
            lin[shape].append(ws)
            params[shape].append(p)
        poly.append(fit_poly(X, eps, np.sqrt(de), R))
    return {a: np.array(v) for a, v in lin.items()}, np.array(poly), params


def correct(m, X, t, arm, coefs):
    """E136's corrected posterior mean m - (sqrt(Delta) / alpha) r(x, t), for any arm (same arithmetic)."""
    if arm == "kernel":
        return m
    al, de = alpha_delta(t)
    i, j, f = e136.level_weights(t)
    c = (1 - f) * coefs[i] + f * coefs[j]
    r = apply_poly(X, c) if arm == "poly" else e136.apply_filter(X, c)
    return m - (np.sqrt(de) / al) * r


def corrected_pm(grid, w, lk, arm, coefs):
    def pm(X, t):
        al, de = alpha_delta(t)
        return correct(grid_bp_batch(grid, w, lk, X, al, de)[0], X, t, arm, coefs)
    return pm


def risks(grid, w, lk, coefs, bundle) -> dict:
    """e136.risk for every arm, with BP run once per level (the corrections act after BP)."""
    pairs = {a: [] for a in ARMS}
    for t, (X, m_ref) in bundle.items():
        al, de = alpha_delta(t)
        m = grid_bp_batch(grid, w, lk, X, al, de)[0]
        for a in ARMS:
            pairs[a].append(e129.e03._sq(correct(m, X, t, a, coefs.get(a)), m_ref, X, t, e129.e03.REGIONS["all"]))
    return {a: (e129.e03._risk(p), [float(np.sqrt(x / y)) if y > 0 else float("nan") for x, y in p])
            for a, p in pairs.items()}


# ============================================================================================ exact

def exact_floors(S: np.ndarray, P: np.ndarray, R: int = 31) -> dict:
    """Pooled floors (E83's metric) of every linear arm for target chain P; shape parameters chosen per level."""
    L = len(S)
    B = e136.shifts(L, R)
    num = {a: 0.0 for a in ("kernel", "filter", *[f"r{r}" for r in RADII], "power", "gauss")}
    den = 0.0
    for t in T_SCHEDULE:
        de = 1.0 - np.exp(-2.0 * t)
        Q, Pn = e133.noised(S, t), e133.noised(P, t)
        Qi, Pi = np.linalg.inv(Q), np.linalg.inv(Pn)
        D = np.sqrt(de) * (Qi - Pi)
        G = np.array([[np.trace(Bi @ Q @ Bj.T) for Bj in B] for Bi in B])
        b = np.array([np.trace(D @ Q @ Bi.T) for Bi in B])
        ws = {"kernel": np.zeros(2 * R + 1), "filter": np.linalg.solve(G, b)}
        ws.update({f"r{r}": radius_filter(G, b, r) for r in RADII})
        ws["power"] = shape_filter(G, b, "power", BETAS)[0]
        ws["gauss"] = shape_filter(G, b, "gauss", ELLS)[0]
        for a, wv in ws.items():
            E = sum(wi * Bi for wi, Bi in zip(wv, B)) - D
            num[a] += float(np.trace(E @ Q @ E.T)) / de
        den += float(np.trace(Qi))
    return {f"floor_{a}": float(np.sqrt(v / den)) for a, v in num.items()}


def part_exact(cfg, out) -> None:
    rows = []
    for H in cfg["hurst"]:
        S = e83.fgn_cov(float(H))
        c1 = float(S[0, 1])
        targets = {"direct": (c1, float(np.sqrt(1.0 - c1 * c1)))}
        targets["diffusion"] = e133.diffusion_target(S, *targets["direct"])[:2]
        for fit, (r, s) in targets.items():
            row = dict(hurst=float(H), fit=fit, rho=r, s=s, **exact_floors(S, e133.chain_cov(r, s, len(S))))
            rows.append(row)
            print(f"  [E137 exact] H={H:.2f} {fit:9s} " + " ".join(f"{k[6:]} {v:.4f}" for k, v in row.items()
                                                                if k.startswith("floor_")), flush=True)
    write_csv(Path(out) / "exact.csv", rows)


# ============================================================================================ cells

def _cell(args):
    cfg, H, seed, fit, out = args
    n = int(cfg["n_fgn"])
    base = dict(family="fgn", hurst=H, seed=seed, n=n, fit=fit)
    try:
        t0 = time.time()
        kern, frozen = e136.load_kernel(cfg, H, seed, fit)
        grid, w = make_grid(cfg["e_half_width"], int(cfg["e_grid_size"]))
        lk = kern.log_transition_matrix(grid)
        test = e83.bundle(cfg, "test", H, seed)
        A = e83.sample(H, rng_for("e83-train", H, seed, n), n)
        lin, poly, params = fit_all(cfg, lk, grid, w, A, H, seed, fit)
        fit_wall = time.time() - t0
        key = f"H{H:.2f}_s{seed}_{fit}"
        R = int(cfg["radius"])
        np.savez_compressed(ensure_dir(Path(out) / "coefs") / f"{key}.npz", poly=poly, levels=np.array(T_SCHEDULE),
                            beta=np.array(params["power"]), ell=np.array(params["gauss"]), **lin)
        coefs = dict(lin, poly=poly)
        rows = []
        scored = risks(grid, w, lk, coefs, test)
        for arm in ARMS:
            pm = corrected_pm(grid, w, lk, arm, coefs.get(arm))
            r, per = scored[arm]
            row = {**base, "arm": arm, "failed": 0, "test_risk": r, "frozen_test_risk": frozen,
                   "risk_levels": ";".join(f"{v:.6f}" for v in per), "fit_wall": fit_wall,
                   "radius": R, "n_draws": int(cfg["n_draws"]),
                   "shape_param": ";".join(f"{p:g}" for p in params[arm]) if arm in params else "",
                   "lin_norm": "", "prod_norm": "", "gen_wall": "", "gen_var": "", "gen_mean": "", "gen_acf": ""}
            if arm == "poly":
                row["lin_norm"] = ";".join(f"{np.linalg.norm(v[:2 * R + 1]):.6g}" for v in poly)
                row["prod_norm"] = ";".join(f"{np.linalg.norm(v[2 * R + 1:]):.6g}" for v in poly)
            if arm in GEN_ARMS:
                t1 = time.time()
                Y = e109.generate(pm, (int(cfg["n_seq"]), int(cfg["seq_len"])), e129.ladder(cfg),
                                  rng_for("e136-gen", H, seed, fit))
                row.update(gen_wall=time.time() - t1, gen_var=float(Y.var()), gen_mean=float(Y.mean()),
                           gen_acf=";".join(f"{v:.6f}" for v in ds.acf(Y, int(cfg["acf_lags"]))))
            rows.append(row)
        print(f"  [E137] {key}: " + "  ".join(f"{x['arm']} {x['test_risk']:.5f}" for x in rows)
              + f"  (frozen {frozen:.5f}, {time.time() - t0:.0f}s)", flush=True)
        return rows
    except FloatingPointError as exc:
        print(f"  [E137] H={H} s={seed} {fit} FAILED: {exc}", flush=True)
        return [{**base, "arm": a, "failed": 1, "error": str(exc)} for a in ARMS]


def part_cells(cfg, out, workers) -> None:
    cells = [(cfg, float(H), int(s), f, str(out)) for f in cfg["fits"] for H in cfg["hurst"] for s in cfg["seeds"]]
    print(f"  cells: {len(cells)}", flush=True)
    write_csv(Path(out) / "e137.csv", run_cells(cells, _cell, workers, out, "e137.csv",
                                                key=lambda c: f"H{c[1]}_s{c[2]}_{c[3]}"))


def main() -> None:
    parser = experiment_parser("e137_global_correctors", "Other closed-form global corrections on fGn near 1/2")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    wk = args.workers
    parts = {"exact": ("Gaussian floors of every linear arm", part_exact),
             "cells": ("closed-form corrections of E129's kernels", lambda c, o: part_cells(c, o, wk))}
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
