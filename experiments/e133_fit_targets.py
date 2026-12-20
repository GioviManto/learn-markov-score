#!/usr/bin/env python
"""E133 — direct against diffusion fit on fGn near H = 1/2: the exact targets, and the error against n.

Jerome's point 1 (16 Dec 2026): the kernel learned through diffusion has a larger error than the maximum-likelihood one.
Two effects can separate the fits: a different TARGET (the best kernel under each objective, when the data are not
first-order) and a different ESTIMATION NOISE (noising throws information away).

Parts
-----
exact   no data. fGn is Gaussian, so within Gaussian first-order chains (first site N(0, 1), a_{k+1} = rho a_k + s eps)
        each fit's target has a closed form or a two-parameter minimisation:
            direct     rho = C(1), s^2 = 1 - rho^2                 (maximum likelihood on clean windows)
            diffusion  argmin over (rho, s) of sum_t KL(N(0, Q_t) || N(0, P_t))   (EM on windows noised at the twelve
                       levels, equal weight per level), Q_t = alpha^2 Sigma_H + Delta I, P_t = alpha^2 Sigma_chain + Delta I
        and the error floor of each under E83's pooled relative risk:
            floor^2 = sum_t tr(D_t Q_t D_t) / sum_t tr(Q_t^-1),   D_t = Q_t^-1 - P_t^-1        -> exact.csv
sweep   E129's two fits exactly (energy kernel, initialisation, ladders, selection on E83's validation bundle, test risk
        on E83's test bundle) at H 0.45, 0.5, 0.55, n 256, 1024, 8192, seeds 0-3, without generation; plus the direct
        refit at n = 2048, seed 0 per H (gate G1 against E129's frozen rows)                     -> e133.csv

PREDECLARED in experiments/registry/E133.json (G1-G3, P1-P4, R1, D1-D3) before this file was written.

    python experiments/e133_fit_targets.py --quick --output-dir outputs/E133_quick --workers 2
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
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402
from markov_score.em import clean_statistics, fit_em  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

T_SCHEDULE = e83.T_SCHEDULE
N_SITES = e83.N_SITES

SETTINGS = dict(e129.SETTINGS, exact_hurst=tuple(round(0.30 + 0.05 * i, 2) for i in range(13)),
                sweep_hurst=(0.45, 0.5, 0.55), sweep_sizes=(8192, 1024, 256), sweep_seeds=(0, 1, 2, 3),
                gate_size=2048, gate_seed=0, acf_lag=8)
QUICK = dict(e129.QUICK, exact_hurst=(0.4, 0.5, 0.6), sweep_hurst=(0.5,), sweep_sizes=(32,), sweep_seeds=(0,),
             gate_size=16)


# ============================================================================================ exact

def chain_cov(rho: float, s: float, L: int = N_SITES) -> np.ndarray:
    """Covariance of a_1 ~ N(0, 1), a_{k+1} = rho a_k + s eps: Var a_k = v_k, Cov(a_j, a_k) = rho^|k-j| v_min(j,k)."""
    v = np.empty(L)
    v[0] = 1.0
    for k in range(1, L):
        v[k] = rho * rho * v[k - 1] + s * s
    i, j = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    return rho ** np.abs(i - j) * v[np.minimum(i, j)]


def noised(S: np.ndarray, t: float) -> np.ndarray:
    a2, de = np.exp(-2.0 * t), 1.0 - np.exp(-2.0 * t)
    return a2 * S + de * np.eye(len(S))


def kl_gauss(Q: np.ndarray, P: np.ndarray) -> float:
    """KL(N(0, Q) || N(0, P))."""
    return 0.5 * float(np.trace(np.linalg.solve(P, Q)) - len(Q) + np.linalg.slogdet(P)[1] - np.linalg.slogdet(Q)[1])


def floor(S_true: np.ndarray, S_model: np.ndarray) -> float:
    """E83's pooled relative risk sqrt(sum_t E|s_model - s_true|^2 / sum_t E|s_true|^2) in expectation, s = -Q^-1 x."""
    num = den = 0.0
    for t in T_SCHEDULE:
        Q, P = noised(S_true, t), noised(S_model, t)
        Qi, Pi = np.linalg.inv(Q), np.linalg.inv(P)
        D = Qi - Pi
        num += float(np.trace(D @ Q @ D))
        den += float(np.trace(Qi))
    return float(np.sqrt(num / den))


def diffusion_target(S: np.ndarray, rho0: float, s0: float) -> tuple[float, float, float]:
    from scipy.optimize import minimize

    def f(p):
        return sum(kl_gauss(noised(S, t), noised(chain_cov(p[0], abs(p[1])), t)) for t in T_SCHEDULE)

    res = minimize(f, [rho0, s0], method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-13, maxiter=8000))
    return float(res.x[0]), float(abs(res.x[1])), float(res.fun)


def part_exact(cfg, out) -> None:
    rows = []
    lag = int(cfg["acf_lag"])
    for H in cfg["exact_hurst"]:
        S = e83.fgn_cov(float(H))
        c1 = float(S[0, 1])
        rd, sd = c1, float(np.sqrt(1.0 - c1 * c1))
        rf, sf, kl = diffusion_target(S, rd, sd)
        kl_direct = sum(kl_gauss(noised(S, t), noised(chain_cov(rd, sd), t)) for t in T_SCHEDULE)
        row = dict(hurst=float(H), c1=c1, rho_direct=rd, s_direct=sd, rho_diffusion=rf, s_diffusion=sf,
                   kl_direct=float(kl_direct), kl_diffusion=kl, floor_direct=floor(S, chain_cov(rd, sd)),
                   floor_diffusion=floor(S, chain_cov(rf, sf)), lag=lag, c_lag_exact=float(S[0, lag]),
                   c_lag_direct=rd ** lag, c_lag_diffusion=rf ** lag)
        rows.append(row)
        print(f"  [E133 exact] H={H:.2f} rho {rd:+.4f} -> {rf:+.4f}  floor {row['floor_direct']:.4f} / "
              f"{row['floor_diffusion']:.4f}", flush=True)
    write_csv(Path(out) / "exact.csv", rows)


# ============================================================================================ sweep

def _fit_cell(args):
    cfg, H, seed, n, fit, out = args
    try:
        val, test = e83.bundle(cfg, "val", H, seed), e83.bundle(cfg, "test", H, seed)
        base = dict(family="fgn", hurst=H, seed=seed, n=n, fit=fit, val_bundle=e129.e03._bundle_hash(val),
                    test_bundle=e129.e03._bundle_hash(test))
        A = e83.sample(H, rng_for("e83-train", H, seed, n), n)
        grid, w = make_grid(cfg["e_half_width"], int(cfg["e_grid_size"]))
        ck = tuple(int(c) for c in cfg["energy_ladder"])
        k0 = e129.energy0(cfg, "e129-energy-init", H, seed)
        t0 = time.time()
        if fit == "direct":
            saved, _ = e58.fit_clean_ladder(k0, grid, clean_statistics(grid, A), set(ck))
        else:
            _, _, saved = fit_em(k0, grid, w, e83.groups(A, H, seed), n_iters=max(ck), tol=1e-12, checkpoints=set(ck))
        best, best_v, curve = e129.select(saved, lambda k: e129._risk(k.log_transition_matrix(grid), grid, w, val))
        kb, info = e129.fit_info(saved, best, best_v, curve, t0)
        row = {**base, "failed": 0, **info, "test_risk": e129._risk(kb.log_transition_matrix(grid), grid, w, test)}
        print(f"  [E133] H={H} n={n} s={seed} {fit:9s} test={row['test_risk']:.5f} ck={best} "
              f"({time.time() - t0:.0f}s)", flush=True)
        return [row]
    except FloatingPointError as exc:
        print(f"  [E133] H={H} n={n} s={seed} {fit} FAILED: {exc}", flush=True)
        return [dict(family="fgn", hurst=H, seed=seed, n=n, fit=fit, failed=1, error=str(exc))]


def part_sweep(cfg, out, workers) -> None:
    cells = [(cfg, float(H), int(s), int(n), f, str(out)) for n in cfg["sweep_sizes"] for f in ("diffusion", "direct")
             for H in cfg["sweep_hurst"] for s in cfg["sweep_seeds"]]                # largest n and EM first
    cells += [(cfg, float(H), int(cfg["gate_seed"]), int(cfg["gate_size"]), "direct", str(out)) for H in cfg["sweep_hurst"]]
    print(f"  cells: {len(cells)}", flush=True)
    write_csv(Path(out) / "e133.csv", run_cells(cells, _fit_cell, workers, out, "e133.csv",
                                                key=lambda c: f"H{c[1]}_n{c[3]}_s{c[2]}_{c[4]}"))


def main() -> None:
    parser = experiment_parser("e133_fit_targets", "Direct against diffusion fit on fGn near H = 1/2")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"exact": ("Gaussian targets and floors", part_exact),
             "sweep": ("both fits against n", lambda c, o: part_sweep(c, o, w))}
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
