"""The same E-step in JAX, on the problems of bench_estep.py: is another array library faster? (JAX is not a dependency of the package.)

    PYTHONPATH=src:bench python bench/bench_jax.py --grid 401 101 --fits 1 16 64

Compiled scans over the sites, stacked over fits with vmap; float64; best of --reps after the first call. Prints the largest relative difference
of the transition statistics from the torch engine's, so that a fast wrong answer cannot pass.
"""
import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


def estep(lk, X, al, de, g, w):
    K = jnp.exp(lk)
    le = -0.5 * (X[..., None] - al[:, None, None] * g) ** 2 / de[:, None, None]
    sh = le.max(-1)
    ell = jnp.exp(le - sh[..., None]).transpose(1, 0, 2)
    f0 = jnp.broadcast_to(jnp.exp(-0.5 * g ** 2) / jnp.sqrt(2 * jnp.pi), (X.shape[0], len(g)))

    def forward(f, e):
        o = (f * e * w) @ K.T
        m = (o * w).sum(-1)
        return o / m[:, None], (f, m)

    def backward(c, x):
        (b, C), (e, f, fp, ep, m) = c, x
        G = b * e * w
        part = m * (G * f).sum(-1)
        C = C + (G / part[:, None]).T @ (fp * ep * w)
        o = G @ K
        return (o / (o * w).sum(-1)[:, None], C), None

    last, (fs, ms) = jax.lax.scan(forward, f0, ell[:-1])
    fs = jnp.concatenate([fs, last[None]])
    (_, C), _ = jax.lax.scan(backward, (jnp.ones_like(f0), jnp.zeros_like(K)), (ell[1:], fs[1:], fs[:-1], ell[:-1], ms), reverse=True)
    ev = jnp.log(ms).sum(0) + jnp.log((last * ell[-1] * w).sum(-1)) + sh.sum(-1) - 0.5 * X.shape[1] * jnp.log(2 * jnp.pi * de)
    return C * K, ev.sum()


def main():
    from bench_estep import make_problem
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--grid", type=int, nargs="+", default=[401])
    ap.add_argument("--fits", type=int, nargs="+", default=[1, 16, 64])
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    run = jax.jit(jax.vmap(estep, in_axes=(0, 0, 0, 0, None, None)))
    for N in a.grid:
        for F in a.fits:
            grid, w, lks, X, alpha, delta, _ = make_problem(a.n, 32, N, F)
            args = [jnp.asarray(v) for v in (lks, X, alpha, delta, grid, w)]
            t = time.perf_counter()
            r = jax.block_until_ready(run(*args))
            first, best = time.perf_counter() - t, np.inf
            for _ in range(a.reps):
                t = time.perf_counter()
                jax.block_until_ready(run(*args))
                best = min(best, time.perf_counter() - t)
            import torch
            from gridbp.engine import estep as reference
            ref = reference(*(torch.tensor(np.asarray(v[:1])) for v in (lks,)), torch.tensor(grid), torch.tensor(w), *(torch.tensor(v[:1]) for v in (X, alpha, delta))).xi[0].numpy()
            print(json.dumps(dict(engine="jax", device=str(jax.devices()[0]), N=N, n=a.n, F=F, ms_per_fit=1e3 * best / F, first_call_s=first,
                                  difference_from_torch=float(np.abs(np.asarray(r[0][0]) - ref).max() / ref.max()))), flush=True)


if __name__ == "__main__":
    main()
