"""Is a generated set close to its TRAINING windows, or to any windows of the data? (the control of 25 Dec 2026)

A set of generated windows is scored with E117's mem_metrics against (i) its training set, rebuilt by E117's data_of and
checked against the stored distances, and (ii) R sets of the same size n that no model saw: new windows of the true chain
(Laplace), windows of the training recording outside the training set (hairpin). Then

    pull = (median distance ratio to the training set) / (median over the R sets of the same ratio);   1 = no pull.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
import e98_hairpin as e98  # noqa: E402
import e117_memorization_dynamics as e117  # noqa: E402

from markov_score.priors import LaplaceAR1  # noqa: E402
from markov_score.utils import rng_for  # noqa: E402

R = 24


def cell_data(ds: str, n: int, seed: int, r: int = R) -> dict:
    """Training windows, held-out windows, r unseen sets of size n, and the data's standard deviation."""
    cfg = dict(e117.SETTINGS)
    D = e117.data_of(cfg, ds, seed, n)
    rng = rng_for("nn-control", ds, n, seed)
    if ds == "laplace":
        prior = LaplaceAR1(e117.FROZEN.rho)
        fresh, sd = [np.stack([prior.sample(rng, 32) for _ in range(n)]) for _ in range(r)], 1.0
    else:
        pool, A = e98.train_pool(cfg["hairpin"], D["data"]).astype(float), D["A"].astype(float)
        keep = pool[((pool[:, None, :] - A[None]) ** 2).sum(-1).min(1) > 1e-12]
        fresh, sd = [keep[rng.permutation(len(keep))[:n]] for _ in range(r)], float(pool.std())
    return dict(A=D["A"].astype(float), H=D["H"].astype(float), fresh=fresh, sd=sd)


def score(G: np.ndarray, d1: np.ndarray, data: dict) -> dict:
    G = np.asarray(G, float)
    a = e117.mem_metrics(G, data["A"], data["H"])
    b = [e117.mem_metrics(G, f, data["H"]) for f in data["fresh"]]
    ratio = float(np.median([m["med_ratio"] for m in b]))
    return dict(check=float(np.abs(e117.nn_two(G, data["A"])[0] - d1).max()), sd=float(G.std() / data["sd"]), f_mem=a["f_mem"],
                nn_train=a["nn_kl"], nn_fresh=float(np.median([m["nn_kl"] for m in b])), ratio_train=a["med_ratio"],
                ratio_fresh=ratio, pull=a["med_ratio"] / ratio)
