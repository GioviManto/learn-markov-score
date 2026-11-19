#!/usr/bin/env python
"""E83 — fractional Gaussian noise: Jerome's fBM test of the first-order assumption, with the exact score known.

fGn is the stationary increment process of fractional Brownian motion: Gaussian, unit variance, lag-k correlation
r(k) = (|k+1|^2H - 2|k|^2H + |k-1|^2H) / 2, first-order Markov only at H = 1/2 (white noise). The data are Gaussian, so

    reference   the exact posterior mean  e^{-t} Sigma (e^{-2t} Sigma + Delta_t I)^{-1} x
    floor1      the Gaussian denoiser of the Chow-Liu chain (the best first-order model, markov_approx)
    floor2      the Gaussian denoiser of the best second-order chain (Yule-Walker on lags 1 and 2)

and the arms are E62's, imported, not copied: first (C = 8 mixture by EM through first-order grid BP), pair (two-lag
mixture by EM through pair-state BP), and E03's mlp and window (DSM on the clean chains).

Parts
-----
arms   H x seeds x sizes x arms -> arms.csv, one row per (H, seed, n, arm, t)

PREDECLARED in experiments/registry/E83.json (G1-G2, P1-P4, D1-D3) before this file was written.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e62_second_order as e62  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402
from markov_score.markov_approx import chow_liu_chain_covariance  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

e03 = e62.e03
N_SITES, T_SCHEDULE = e62.N_SITES, e62.T_SCHEDULE
HURST = (0.3, 0.5, 0.6, 0.7, 0.8, 0.9)
ARMS = ("pair", "first", "window", "mlp", "floor1", "floor2")       # slowest first

SETTINGS = dict(e62.SETTINGS, hurst=HURST, sizes=(512, 2048), arms=ARMS)
QUICK = dict(e62.QUICK, hurst=(0.5, 0.8), sizes=(32,), arms=ARMS)


# ---------------------------------------------------------------------------------------- the process

def fgn_cov(H: float, d: int = N_SITES) -> np.ndarray:
    k = np.arange(d)
    r = 0.5 * (np.abs(k + 1.0) ** (2 * H) - 2 * np.abs(k) ** (2 * H) + np.abs(k - 1.0) ** (2 * H))
    return r[np.abs(k[:, None] - k[None, :])]


def first_order_cov(S: np.ndarray) -> np.ndarray:
    """Chow-Liu chain with S's adjacent correlations; the identity when they vanish (H = 1/2)."""
    r = np.array([S[k, k + 1] for k in range(len(S) - 1)])
    if np.allclose(r, 0.0):
        return np.diag(np.diag(S))
    return chow_liu_chain_covariance(S)


def second_order_cov(S: np.ndarray) -> np.ndarray:
    r = S[0]
    phi = np.linalg.solve(np.array([[1.0, r[1]], [r[1], 1.0]]), r[1:3])
    rho = [1.0, r[1]]
    for _ in range(2, len(S)):
        rho.append(phi[0] * rho[-1] + phi[1] * rho[-2])
    rho = np.array(rho)
    k = np.arange(len(S))
    return rho[np.abs(k[:, None] - k[None, :])]


def gaussian_means(cov: np.ndarray, X: np.ndarray, t: float) -> np.ndarray:
    al, de = alpha_delta(t)
    return X @ (al * cov @ np.linalg.inv(al ** 2 * cov + de * np.eye(len(cov)))).T


def closed_form_floor(S: np.ndarray, Q: np.ndarray) -> float:
    """Pooled relative score error of the Gaussian denoiser of Q on data ~ N(0, S), in closed form (gate G1)."""
    num = den = 0.0
    for t in T_SCHEDULE:
        al, de = alpha_delta(t)
        St, Qt = al ** 2 * S + de * np.eye(len(S)), al ** 2 * Q + de * np.eye(len(S))
        Pe, E = np.linalg.inv(St), np.linalg.inv(Qt) - np.linalg.inv(St)
        num += np.trace(E @ St @ E.T); den += np.trace(Pe @ St @ Pe.T)
    return float(np.sqrt(num / den))


def sample(H: float, rng: np.random.Generator, n: int) -> np.ndarray:
    L = np.linalg.cholesky(fgn_cov(H))
    return rng.standard_normal((n, N_SITES)) @ L.T


def bundle(cfg, kind: str, H: float, seed: int) -> dict:
    S = fgn_cov(H)
    rng = rng_for(f"e83-{kind}", H, seed)
    A = sample(H, rng, cfg["n_val"] if kind == "val" else cfg["n_test"])
    out = {}
    for t in T_SCHEDULE:
        al, de = alpha_delta(t)
        X = al * A + np.sqrt(de) * rng.standard_normal(A.shape)
        out[t] = (X, gaussian_means(S, X, t))
    return out


def groups(A: np.ndarray, H: float, seed: int):
    idx = np.array_split(rng_for("e83-train-em-split", H, seed).permutation(len(A)), len(T_SCHEDULE))
    noise = rng_for("e83-train-em-noise", H, seed)
    out = []
    for t, ix in zip(T_SCHEDULE, idx):
        al, de = alpha_delta(t)
        out.append((al * A[ix] + np.sqrt(de) * noise.standard_normal(A[ix].shape), al, de))
    return out


# ---------------------------------------------------------------------------------------- arms

def _arm_cell(args):
    cfg, H, seed, n, arm = args
    import torch
    torch.set_num_threads(int(cfg["torch_threads"]))
    val, test = bundle(cfg, "val", H, seed), bundle(cfg, "test", H, seed)
    base = {"hurst": H, "seed": seed, "n_chains": n, "val_bundle": e03._bundle_hash(val),
            "test_bundle": e03._bundle_hash(test)}
    S = fgn_cov(H)
    try:
        if arm in ("floor1", "floor2"):
            Q = first_order_cov(S) if arm == "floor1" else second_order_cov(S)
            pairs = [e03._sq(gaussian_means(Q, X, t), m_ref, X, t, e03.REGIONS["all"]) for t, (X, m_ref) in test.items()]
            info = {"closed_form": closed_form_floor(S, Q)}
        else:
            A = sample(H, rng_for("e83-train", H, seed, n), n)
            if arm == "first":
                grid, w = make_grid(cfg["half_width"], cfg["grid_size"])
                k, mu_fn, info = e62.fit_first(cfg, groups(A, H, seed), grid, w, val, (H, seed, n))
                pairs = e62._first_pairs(k, grid, w, mu_fn, test)
                info["theta"] = ";".join(f"{v:.10g}" for v in k.theta)
            elif arm == "pair":
                grid, w = make_grid(cfg["half_width"], cfg["pair_grid"])
                k, info = e62.fit_pair(cfg, groups(A, H, seed), grid, w, val, (H, seed, n))
                pairs = e62._pair_pairs(k, grid, w, test)
                info["theta"] = ";".join(f"{v:.10g}" for v in k.theta)
            else:
                net = cfg["nets"][arm]
                den, info = e03._train_select(cfg, arm, net["hp"], net["lr"], net["mode"], A, val, seed, 0)
                pairs = e03._eval(den, test, "all")
    except FloatingPointError as exc:       # E33 amendment 3: a failed fit is a row, and it counts against
        print(f"  [E83] H={H:.2f} seed={seed} n={n:>5} {arm:6s} FAILED: {exc}", flush=True)
        return [{**base, "arm": arm, "t": t, "failed": 1, "stop_reason": f"FloatingPointError: {exc}",
                 "risk_pooled": np.nan} for t in T_SCHEDULE]
    rows = e62._rows(base, arm, pairs, info)
    print(f"  [E83] H={H:.2f} seed={seed} n={n:>5} {arm:6s} pooled={rows[0]['risk_pooled']:.4f}", flush=True)
    return rows


def part_arms(cfg, out, workers):
    cells = [(cfg, H, s, n, a) for n in sorted(cfg["sizes"], reverse=True) for a in cfg["arms"]
             for H in cfg["hurst"] for s in cfg["seeds"]]
    print(f"  arms: {len(cells)} cells", flush=True)
    write_csv(Path(out) / "arms.csv", run_cells(cells, _arm_cell, workers, out, "arms.csv",
                                                key=lambda c: f"H{c[1]:.2f}_s{c[2]}_n{c[3]}_{c[4]}"))


def main() -> None:
    parser = experiment_parser("e83_fgn", "first-order EM-BP against fractional Gaussian noise, exact score known")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"arms": ("the arms on fGn", lambda c, o: part_arms(c, o, w))}
    if args.list_parts:
        print("\n".join(parts)); return
    selected = select_parts(parts, args.only)
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected) if args.only else "all"
    resolved = {"n_sites": N_SITES, "t_schedule": list(T_SCHEDULE), "quick": args.quick,
                "parts": list(selected), "overrides": args.set, **cfg}
    write_json(out / f"params_{tag}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(cfg, out)


if __name__ == "__main__":
    main()
