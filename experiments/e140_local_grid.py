#!/usr/bin/env python
"""E140 -- one grid for the whole chain, or a window per site: error and cost as the diffusion noise goes to zero.

For each kernel and noise level, the posterior mean on the paper's kind of grid (N points on [-8, 8]) and on per-site windows
(gridbp.local, n points each) against a reference that both must reach. Error: root-mean-square change of the predicted noise,
sqrt(mean (alpha^2 / delta) (m - m_ref)^2), so 1 is the size of the noise itself. Time: per sequence, one thread or one GPU.

    python experiments/e140_local_grid.py --out outputs/E140 --device cpu
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adaptive_data as ad  # noqa: E402
from gridbp import engine, grids, local  # noqa: E402

A, L = 8.0, 32
FLOOR = -2000.0
TIMES = (1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0, 2.0, 3.0)
GLOBAL, LOCAL = (101, 201, 401, 801), (17, 33, 65, 129)
KERNELS = ("gauss", "laplace", "field_T0.3", "field_T1")


def kernel_fn(name):
    """log K(out | in) as a function of two reals, for batches of links (Q, K), (Q, J) -> (Q, K, J)."""
    if name == "gauss":
        v = 1 - ad.RHO ** 2
        return lambda o, i: -0.5 * (o[:, :, None] - ad.RHO * i[:, None, :]) ** 2 / v - 0.5 * np.log(2 * np.pi * v), None
    if name == "laplace":
        b = np.sqrt((1 - ad.RHO ** 2) / 2)
        return lambda o, i: -torch.abs(o[:, :, None] - ad.RHO * i[:, None, :]) / b - np.log(2 * b), None
    # the field's kernel is known through its values on any grid: read them from a fine table (3,201 points) by linear
    # interpolation of the log kernel; every method below reads the same table, so its error cancels in the comparison
    chain = ad.true_kernel(name)
    n = 3201
    g = np.linspace(-A, A, n)
    # far from the wells the density underflows to log 0; a finite floor keeps 0 * -inf out of the interpolation
    T = torch.as_tensor(np.maximum(chain.log_transition_matrix(g), FLOOR))
    mu = torch.as_tensor(np.maximum(chain.log_stationary(g), FLOOR))
    h = 2 * A / (n - 1)

    def at(x):
        u = ((x + A) / h).clamp(0, n - 1 - 1e-9)
        i = u.long()
        return i, u - i

    def f(o, i):
        T_ = T.to(o.device)
        (a, r), (b, s) = at(o), at(i)
        a, r, b, s = a[:, :, None], r[:, :, None], b[:, None, :], s[:, None, :]
        return (1 - r) * ((1 - s) * T_[a, b] + s * T_[a, b + 1]) + r * ((1 - s) * T_[a + 1, b] + s * T_[a + 1, b + 1])

    def first(x):
        i, r = at(x)
        m = mu.to(x.device)
        return (1 - r) * m[i] + r * m[i + 1]
    return f, first


def global_mean(k, first, X, al, de, n):
    G = grids.uniform(A, n)
    g, w = (torch.as_tensor(x, device=X.device)[None] for x in (G.points, G.weights))
    r = engine.estep(k(g, g), g, w, X[None], al, de, log_mu=None if first is None else first(g), return_means=True, stats=False, check=False)
    return r.means[0]


def timed(fn, sync, reps):
    out = fn()
    sync()
    best = np.inf
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        sync()
        best = min(best, time.perf_counter() - t)
    return out, best


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--kernels", default=",".join(KERNELS))
    a = ap.parse_args()
    dev = torch.device(a.device)
    if dev.type == "cpu":
        torch.set_num_threads(1)
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in a.kernels.split(","):
        k, first = kernel_fn(name)
        chain, rng = ad.true_kernel(name), np.random.default_rng(140)
        W = chain.sample_batch(rng, a.batch, L) if name in ad.FIELD else np.stack([chain.sample(rng, L) for _ in range(a.batch)])
        Z = rng.standard_normal(W.shape)
        for t in TIMES:
            al, de = float(np.exp(-t)), float(-np.expm1(-2 * t))
            X = torch.as_tensor(al * W + np.sqrt(de) * Z, device=dev)
            # both families refined well past every setting tested; their distance bounds the reference's own error
            fine = local.posterior(k, X, al, de, A, 385, log_mu=first)[0]
            other = local.posterior(k, X, al, de, A, 257, log_mu=first)[0]
            if t >= 0.2:                                     # wide windows: the global grid is the better reference
                fine, other = global_mean(k, first, X, al, de, 1601), global_mean(k, first, X, al, de, 1201)
            err = lambda m: float(torch.sqrt((al ** 2 / de * (m - fine) ** 2).mean()).nan_to_num(nan=np.inf))      # noqa: E731
            ref = err(other)
            for kind, sizes in (("global", GLOBAL), ("local", LOCAL)):
                for n in sizes:
                    fn = (lambda n=n: global_mean(k, first, X, al, de, n)) if kind == "global" else \
                        (lambda n=n: local.posterior(k, X, al, de, A, n, log_mu=first)[0])
                    m, s = timed(fn, sync, a.reps)
                    rows.append(dict(kernel=name, t=t, method=kind, points=n, error=err(m), ref_error=ref, ms_per_seq=1e3 * s / a.batch,
                                     batch=a.batch, device=str(dev)))
            print(name, t, f"ref {ref:.1e} |", " ".join(f"{r['method'][0]}{r['points']}={r['error']:.0e}" for r in rows[-8:]), flush=True)
    with open(out / "local_grid.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    (out / "params.json").write_text(json.dumps(dict(vars(a), torch=torch.__version__, A=A, L=L, threads=torch.get_num_threads()), indent=1))


if __name__ == "__main__":
    main()
