"""Time one E-step: the reference numpy path (markov_score.em) against the batched torch engine.

    PYTHONPATH=src:../../src python bench/bench_estep.py --n 512 --grid 401 --fits 1 4 16 --device cpu --numpy

Every configuration does the same work per fit: n sequences of L sites spread over 12 noise levels, one
transition matrix per fit. Reported: seconds per E-step per fit and the speed-up over numpy at one fit.
On a GPU the first call is a warm-up and is not timed; CUDA calls are synchronised.
"""
from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np
import torch

from gridbp.engine import choose_seq_chunk, estep_chunked

T_LEVELS = np.geomspace(0.05, 3.0, 12)


def make_problem(n, L, N, F, seed=0, hw=8.0):
    rng = np.random.default_rng(seed)
    grid = np.linspace(-hw, hw, N)
    w = np.full(N, grid[1] - grid[0])
    w[[0, -1]] *= 0.5
    lks = []
    for _ in range(F):
        rho = 0.6 + 0.3 * rng.random()
        lk = -np.abs(grid[:, None] - rho * grid[None, :]) / 0.5
        lks.append(lk - np.log((np.exp(lk) * w[:, None]).sum(0, keepdims=True)))
    A = np.zeros((F, n, L))
    A[:, :, 0] = rng.standard_normal((F, n))
    for i in range(1, L):
        A[:, :, i] = 0.8 * A[:, :, i - 1] + 0.6 * rng.laplace(size=(F, n)) / np.sqrt(2)
    lev = rng.integers(0, len(T_LEVELS), (F, n))
    t = T_LEVELS[lev]
    alpha, delta = np.exp(-t), 1 - np.exp(-2 * t)
    X = alpha[..., None] * A + np.sqrt(delta)[..., None] * rng.standard_normal(A.shape)
    return grid, w, np.stack(lks), X, alpha, delta, lev


def time_numpy(grid, w, lks, X, alpha, delta, lev, reps):
    from markov_score.em import e_step_multi
    F, best = lks.shape[0], np.inf
    for _ in range(reps):
        t0 = time.perf_counter()
        for f in range(F):
            groups = [(X[f][lev[f] == j], float(alpha[f][lev[f] == j][0]), float(delta[f][lev[f] == j][0]))
                      for j in range(len(T_LEVELS)) if (lev[f] == j).any()]
            e_step_multi(grid, w, lks[f], groups)
        best = min(best, time.perf_counter() - t0)
    return best / F


def time_torch(grid, w, lks, X, alpha, delta, device, dtype, reps, budget):
    F, n, L = X.shape
    dev = torch.device(device)
    args = [torch.tensor(v, dtype=dtype, device=dev) for v in (lks, grid, w, X, alpha, delta)]
    chunk = choose_seq_chunk(F, n, L, len(grid), budget, 8 if dtype == torch.float64 else 4)

    def run():
        estep_chunked(*args, seq_chunk=chunk, check=False)
        if dev.type == "cuda":
            torch.cuda.synchronize()

    run()                                                    # warm-up
    best = np.inf
    for _ in range(reps):
        t0 = time.perf_counter()
        run()
        best = min(best, time.perf_counter() - t0)
    return best / F, chunk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[512])
    ap.add_argument("--L", type=int, default=32)
    ap.add_argument("--grid", type=int, nargs="+", default=[401])
    ap.add_argument("--fits", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--numpy", action="store_true", help="also time the reference numpy E-step")
    ap.add_argument("--float32", action="store_true")
    ap.add_argument("--budget-gb", type=float, default=2.0)
    ap.add_argument("--out", default=None, help="append JSON lines here")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    dtype = torch.float32 if a.float32 else torch.float64
    gpu = torch.cuda.get_device_name(0) if a.device.startswith("cuda") else ""
    for N in a.grid:
        for n in a.n:
            np_t = time_numpy(*make_problem(n, a.L, N, 1), reps=a.reps) if a.numpy else None
            for F in a.fits:
                p = make_problem(n, a.L, N, F)
                tt, chunk = time_torch(*p[:6], a.device, dtype, a.reps, a.budget_gb * 2 ** 30)
                row = dict(host=platform.node(), device=a.device, gpu=gpu, threads=torch.get_num_threads(), N=N, n=n,
                           L=a.L, F=F, dtype=str(dtype).split(".")[-1], sec_per_fit=tt, seq_chunk=chunk,
                           numpy_sec_per_fit=np_t, speedup_vs_numpy=(np_t / tt if np_t else None))
                print(json.dumps(row), flush=True)
                if a.out:
                    with open(a.out, "a") as fh:
                        fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
