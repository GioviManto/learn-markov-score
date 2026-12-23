"""How to use C cores: P processes with C/P threads each, every process running its own fits. Prints EM iterations per second summed
over the processes, for a neural kernel (E-step and M-step) at a small and a large training size.

    python packages/gridbp/bench/bench_cpu.py --cores 32
"""
import argparse
import json
import multiprocessing as mp
import os
import time


def work(threads, n, N, seconds, barrier, out):
    os.environ["OMP_NUM_THREADS"] = str(threads)
    import numpy as np
    import torch

    from gridbp import engine, grids
    from gridbp.families import Energy
    from gridbp.mstep import GEMState, gem_step
    torch.set_num_threads(threads)
    r = np.random.default_rng(os.getpid())
    G, fam = grids.uniform(8.0, N), Energy(16)
    g, w = torch.tensor(G.points)[None], torch.tensor(G.weights)[None]
    X = torch.tensor(r.standard_normal((1, n, 32)))
    p = fam.init([0])
    st = GEMState.fresh(p, 1e-2)

    def step(p, st):
        lk = fam.log_k(p, g, g, w)
        e = engine.estep(lk, g, w, X, 0.8, 0.36, check=False)
        return gem_step(fam, p, st, e.xi, e.n_edges, g, w, log_k0=lk)

    p, st = step(p, st)
    barrier.wait()
    k, t = 0, time.perf_counter()
    while time.perf_counter() - t < seconds:
        p, st = step(p, st)
        k += 1
    out.put(k / (time.perf_counter() - t))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", type=int, default=os.cpu_count())
    ap.add_argument("--points", type=int, nargs="+", default=[101, 401])
    ap.add_argument("--n", type=int, nargs="+", default=[32, 512])
    ap.add_argument("--seconds", type=float, default=3.0)
    a = ap.parse_args()
    ctx = mp.get_context("spawn")
    for N in a.points:
        for n in a.n:
            P = 1
            while P <= a.cores:
                b, q = ctx.Barrier(P), ctx.Queue()
                ps = [ctx.Process(target=work, args=(a.cores // P, n, N, a.seconds, b, q)) for _ in range(P)]
                [x.start() for x in ps]
                rate = sum(q.get() for _ in ps)
                [x.join() for x in ps]
                print(json.dumps(dict(cores=a.cores, processes=P, threads=a.cores // P, points=N, n=n, iters_per_s=round(rate, 2))), flush=True)
                P *= 4 if a.cores > 8 else 2
