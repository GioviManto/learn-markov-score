#!/usr/bin/env python
"""The excess DSM loss of the two fits of the same kernel on fractional Gaussian noise: learned directly (maximum
likelihood on clean sequences) or through diffusion (EM on copies noised at the twelve levels), n = 256 to 8,192.

E133 and E135 stored the relative score error; the paper reports the DSM loss. Nothing is fitted here: the frozen
parameters (`theta`) are scored again on the same test sequences. Per level t, with Delta = 1 - exp(-2t),
excess = Delta * sum (S_hat - S)^2 / M and Bayes = 1 - Delta * sum S^2 / M; the loss is the mean over the twelve levels
(the identity of e89_dsm_rescore.py). Check printed: the relative score error recomputed on the way equals the stored one.

n = 2,048 comes from E129 (seeds 0-3), the other sizes from E133, whose three check fits at n = 2,048 repeat E129's.
`best_chain` is the exact excess of the best first-order Gaussian chain for that fit (n = infinity), from
outputs/hpc_E135/exact.csv.

    PYTHONPATH=src python tools/core/e133_dsm.py        -> outputs/E133_dsm/dsm.csv  (a few minutes on a laptop)
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "src")]
import e03_baselines as e03
import e83_fgn as e83
import e133_fit_targets as e133

from markov_score.bp_grid import grid_bp_batch, make_grid
from markov_score.energy_kernel import NeuralEnergyKernel
from markov_score.noising import alpha_delta

OUT = ROOT / "outputs" / "E133_dsm"
LEVELS = [float(t) for t in e83.T_SCHEDULE]
DELTA = np.array([alpha_delta(t)[1] for t in LEVELS])
CFG = json.loads((ROOT / "outputs/hpc_E135/params_all.json").read_text())
FITS = ("direct", "diffusion")


def rescore(cell: tuple) -> dict:
    hurst, seed, n, fit, theta, stored = cell
    bundle = e83.bundle(CFG, "test", hurst, seed)
    grid, w = make_grid(CFG["e_half_width"], int(CFG["e_grid_size"]))
    params = np.array([float(v) for v in theta.split(";")])
    kernel = NeuralEnergyKernel.from_theta(params, int(CFG["energy_hidden"]), float(CFG["e_half_width"]))
    log_k = kernel.log_transition_matrix(grid)
    err, ref, size = [], [], None
    for t, (x, mean) in bundle.items():
        e, r = e03._sq(grid_bp_batch(grid, w, log_k, x, *alpha_delta(t))[0], mean, x, t, slice(None))
        err.append(e)
        ref.append(r)
        size = x.size
    err, ref = np.array(err), np.array(ref)
    return dict(hurst=hurst, seed=seed, n=n, fit=fit, excess=float((DELTA * err / size).mean()),
                bayes=float((1 - DELTA * ref / size).mean()), risk=float(np.sqrt(err.sum() / ref.sum())), stored=stored)


def exact_excess(cov: np.ndarray, model: np.ndarray) -> float:
    """The excess DSM loss of the exact score of N(0, model) on data N(0, cov)."""
    out = []
    for t, delta in zip(LEVELS, DELTA):
        q = e133.noised(cov, t)
        gap = np.linalg.inv(q) - np.linalg.inv(e133.noised(model, t))
        out.append(delta * np.trace(gap @ q @ gap) / len(cov))
    return float(np.mean(out))


def main() -> None:
    a = pd.read_csv(ROOT / "outputs/hpc_E133/e133.csv")
    a = a[(a.failed == 0) & (a.n != 2048)]
    b = pd.read_csv(ROOT / "outputs/hpc_E129/e129.csv", low_memory=False)
    b = b[(b.family == "fgn") & (b.kind == "fit") & (b.seed < 4) & b.hurst.round(2).isin(a.hurst.round(2).unique())]
    cells = [(round(r.hurst, 2), int(r.seed), int(r.n), r.fit, r.theta, r.test_risk)
             for d in (a, b) for r in d.itertuples()]
    with ProcessPoolExecutor(6) as pool:
        d = pd.DataFrame(list(pool.map(rescore, cells)))
    print(f"{len(d)} fits; largest |score error / stored - 1| = {(d.risk / d.stored - 1).abs().max():.1e}")
    assert (d.groupby(["hurst", "fit", "n"]).size() == 4).all()
    x = pd.read_csv(ROOT / "outputs/hpc_E135/exact.csv").set_index("hurst")
    best = {(h, f): exact_excess(e83.fgn_cov(h), e133.chain_cov(x[f"rho_{f}"][h], x[f"s_{f}"][h]))
            for h in sorted(d.hurst.unique()) for f in FITS}
    d["best_chain"] = [best[k] for k in zip(d.hurst, d.fit)]
    OUT.mkdir(parents=True, exist_ok=True)
    d.sort_values(["hurst", "fit", "n", "seed"]).to_csv(OUT / "dsm.csv", index=False)
    print((1e3 * d.groupby(["hurst", "fit", "n"]).excess.median().unstack()).round(4).to_string())
    print("best first-order chain x1e3:", {k: round(1e3 * v, 4) for k, v in best.items()})


if __name__ == "__main__":
    main()
