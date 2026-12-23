"""Seconds per EM step and peak memory of a second-order stack (11 fits, as `choose_order` runs them), by grid size.

    python bench/bench_order2.py --device cuda --points 101 285 449 737 --budget-gb 45
"""
import argparse

import numpy as np
import torch

from gridbp import em, grids, order2
from gridbp.families import Energy

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cuda")
ap.add_argument("--points", type=int, nargs="+", default=[101, 285, 449, 737])
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--budget-gb", type=float, default=45.0)
ap.add_argument("--steps", type=int, default=3)
a = ap.parse_args()
r = np.random.default_rng(0)
x = np.zeros((a.n, 32))
x[:, 0] = r.standard_normal(a.n)
for i in range(1, 32):
    x[:, i] = 0.9 * x[:, i - 1] + np.sqrt(0.19) * r.standard_normal(a.n)
X, one, var = x + 0.4 * r.standard_normal(x.shape), np.ones(a.n), np.full(a.n, 0.16)
val = em.ScoreSet(X[:4], one[:4], var[:4], var[:4], np.zeros((4, 32)), np.zeros(4, int))
probs = [em.Problem((k,), X, one, var, val, val, k) for k in range(11)]
for N in a.points:
    G = grids.uniform(5.0, N)
    g, w = (torch.as_tensor(np.tile(v, (11, 1)), device=a.device) for v in (G.points, G.weights))
    fam = Energy(16, 5.0)
    first = em.fit(fam, probs[:1], g[:1], w[:1], (0, 40)).params_at([1], a.device)
    first = {k: v.expand(11, *v.shape[1:]).clone() for k, v in first.items()}
    b = a.budget_gb * 2 ** 30
    see = [1.0] * 5 + [0.0] * 5 + [1.0]
    order2.fit(fam, first, probs, g, w, (0, 1), budget=b, see=see)              # warm-up
    if a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    f = order2.fit(fam, first, probs, g, w, (a.steps,), budget=b, see=see)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if a.device == "cuda" else float("nan")
    print(f"{N} points, n {a.n}: {f.seconds / (a.steps + 1):.2f} s a step, {len(order2.passes(11, N, b, see))} passes, peak {peak:.1f} of {a.budget_gb:g} GB", flush=True)
