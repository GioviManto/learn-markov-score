"""Exact grid BP for a THIRD-order chain, on the triple state s_t = (a_{t-2}, a_{t-1}, a_t): pair_bp one lag further (E107B).

A chain with K3(a_t | a_{t-1}, a_{t-2}, a_{t-3}) is first order in s_t, and the transition shares two coordinates, so the
forward update

    f_t(a_{t-2}, a_{t-1}, a_t) = phi_t(a_t) sum_{a_{t-3}} w f_{t-1}(a_{t-3}, a_{t-2}, a_{t-1}) K3(a_t | a_{t-1}, a_{t-2}, a_{t-3})

is, for each value of the shared pair (a_{t-2}, a_{t-1}), one (B x n) @ (n x n) product: n^4 per chain and site.

Arrays, in NATURAL order (oldest coordinate first; pair_bp stores the newest first). grid (n,), trapezoid weights w (n,).
log_k3[i, j, k, l] = log K3(u_l | a_{t-3} = u_i, a_{t-2} = u_j, a_{t-1} = u_k), each (i, j, k) normalised over l with w.
log_mu3[i, j, k] = log p(a_0 = u_i, a_1 = u_j, a_2 = u_k), normalised with w (x) w (x) w. X (B, L) noisy observations
x_t = alpha a_t + sqrt(delta) eps, L >= 3. Returns the posterior means and variances of every a_t, (B, L).

Messages are densities at the grid points; every sum over a coordinate carries its trapezoid weight. The recursion is in
probability space with a per-chain rescaling at every site; the forward messages of a chunk of chains are held in memory
(L n^3 floats per chain), so the chunk is sized to MEMORY_BYTES. `tests/test_triple_bp.py` checks it against
`pair_bp.pair_bp_batch` when K3 does not depend on a_{t-3}, and against the Gaussian posterior mean of a Gaussian AR(3).
"""
from __future__ import annotations

import numpy as np

from markov_score.pair_bp import _likelihood

MEMORY_BYTES = 256e6


def _kw(k3, w):
    """kw[jk, i, l] = w_i K3(u_l | u_i, u_j, u_k): the forward step, a batched matmul over the shared pair (j, k)."""
    n = len(w)
    return np.ascontiguousarray(np.transpose(k3.reshape(n, n * n, n), (1, 0, 2)) * w[None, :, None])


def _kb(k3, w):
    """kb[jk, l, i] = w_l K3(u_l | u_i, u_j, u_k): the backward step, summing over the NEXT value l."""
    n = len(w)
    return np.ascontiguousarray(np.transpose(k3.reshape(n, n * n, n), (1, 2, 0)) * w[None, :, None])


def triple_bp_batch(grid, weights, log_k3, X, alpha, delta, log_mu3, chunk="auto"):
    """Posterior means and variances of a_t under the third-order chain, for a batch of noisy chains X (B, L)."""
    X = np.asarray(X, dtype=float)
    if X.shape[1] < 3:
        raise ValueError("triple_bp_batch needs chains of at least three sites")
    n = len(grid)
    if chunk == "auto":
        chunk = max(1, int(MEMORY_BYTES // (X.shape[1] * n ** 3 * 8)))
    if chunk is not None and len(X) > chunk:
        parts = [triple_bp_batch(grid, weights, log_k3, X[s:s + chunk], alpha, delta, log_mu3, chunk=None)
                 for s in range(0, len(X), chunk)]
        return tuple(np.concatenate([p[i] for p in parts]) for i in range(2))
    B, L = X.shape
    w = np.asarray(weights, dtype=float)
    k3 = np.exp(log_k3)
    kw, kb = _kw(k3, w), _kb(k3, w)
    phi = _likelihood(grid, X, alpha, delta)                                  # (B, L, n)
    mu3 = np.exp(log_mu3)
    # forward: fw[t][b, i, j, k] = p(a_{t-2} = u_i, a_{t-1} = u_j, a_t = u_k, x_0..t), rescaled; t = 2..L-1
    fw = np.empty((L, B, n, n, n))
    f = mu3[None] * phi[:, 0, :, None, None] * phi[:, 1, None, :, None] * phi[:, 2, None, None, :]
    f /= f.sum(axis=(1, 2, 3), keepdims=True)
    fw[2] = f
    for t in range(3, L):
        g = np.matmul(np.transpose(f.reshape(B, n, n * n), (2, 0, 1)), kw)     # (jk, b, l)
        f = np.transpose(g, (1, 0, 2)).reshape(B, n, n, n) * phi[:, t, None, None, :]
        f /= f.sum(axis=(1, 2, 3), keepdims=True)
        fw[t] = f
    # backward: bk[b, i, j, k] = p(x_{t+1}..L-1 | a_{t-2} = u_i, a_{t-1} = u_j, a_t = u_k), rescaled
    bk = np.ones((B, n, n, n))
    www = w[:, None, None] * w[None, :, None] * w[None, None, :]
    means, vars_ = np.empty((B, L)), np.empty((B, L))

    def put(t, p):
        means[:, t] = p @ grid
        vars_[:, t] = p @ grid ** 2 - means[:, t] ** 2

    for t in range(L - 1, 1, -1):
        post = fw[t] * bk * www[None]
        post /= post.sum(axis=(1, 2, 3), keepdims=True)
        put(t, post.sum(axis=(1, 2)))
        if t == 2:
            put(0, post.sum(axis=(2, 3)))
            put(1, post.sum(axis=(1, 3)))
            break
        # new[b, i, j, k] = sum_l K3(l | i, j, k) w_l phi_t(l) bk[b, j, k, l]
        h = (bk * phi[:, t, None, None, :]).reshape(B, n * n, n)              # [b, jk, l]
        g = np.matmul(np.transpose(h, (1, 0, 2)), kb)                          # (jk, b, i)
        bk = np.transpose(g, (1, 2, 0)).reshape(B, n, n, n)                    # [b, i, j, k]
        bk /= bk.max(axis=(1, 2, 3), keepdims=True)
    return means, vars_


def stationary_triple(log_k3, weights, init=None, iters=50000, tol=1e-12):
    """mu3[i, j, k] = p(a_{t-2} = u_i, a_{t-1} = u_j, a_t = u_k), the fixed point of the triple operator (normalised with
    w (x) w (x) w), by power iteration from the uniform law (or `init`)."""
    w = np.asarray(weights, dtype=float)
    n = len(w)
    kw = _kw(np.exp(log_k3), w)                                                 # [jk, i, l]
    www = w[:, None, None] * w[None, :, None] * w[None, None, :]
    f = np.ones((n, n, n)) if init is None else np.asarray(init, dtype=float).copy()
    f /= np.sum(f * www)
    for _ in range(iters):
        g = np.matmul(np.transpose(f.reshape(n, n * n), (1, 0))[:, None, :], kw)[:, 0, :].reshape(n, n, n)   # [j, k, l]
        g /= np.sum(g * www)
        done = np.max(np.abs(g - f)) < tol * np.max(g)
        f = g
        if done:
            break
    return f


def clean_quadruples(grid, A):
    """xi4[i, j, k, l] for CLEAN chains A (B, L): the histogram of observed quadruples (a_{t-3}, a_{t-2}, a_{t-1}, a_t),
    binned quadrilinearly onto the grid (ar2_kernel.clean_triples' rule in four coordinates: unit mass per quadruple,
    first moments kept)."""
    from markov_score.em import _interp_weights

    A = np.atleast_2d(np.asarray(A, dtype=float))
    n = len(grid)
    out = np.zeros((n, n, n, n))
    L = A.shape[1]
    cols = [_interp_weights(grid, A[:, s:L - 3 + s].ravel()) for s in range(4)]
    pairs = [((c[0], 1 - c[2]), (c[1], c[2])) for c in cols]
    for i_idx, i_w in pairs[0]:
        for j_idx, j_w in pairs[1]:
            for k_idx, k_w in pairs[2]:
                for l_idx, l_w in pairs[3]:
                    np.add.at(out, (i_idx, j_idx, k_idx, l_idx), i_w * j_w * k_w * l_w)
    return out
