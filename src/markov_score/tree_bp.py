"""Grid belief propagation on a binary tree whose leaves are observed and whose internal nodes are hidden (E82).

The model
---------
A complete binary tree of depth D. The root has law mu; every child is drawn from its parent through ONE transition
kernel K(child | parent), the same on every link. Only the 2^D leaves are data; they are observed through the same
independent Gaussian noise as the chain, x = alpha a + sqrt(Delta) z. The 2^D - 1 internal nodes are never seen.

    p(leaves, internal | x)  propto  mu(a_root) prod_links K(a_child | a_parent) prod_leaves ell(x_leaf | a_leaf).

The leaves are not a Markov chain of any order (two leaves far apart are tied through the root), but the posterior is a
tree, so sum-product is exact: one sweep up (leaves to root) and one sweep down (root to leaves). As in bp_grid, the only
approximation is the representation of each message by its values on an equally spaced grid with trapezoid weights.

Indexing. Level d (0 = root, D = leaves) holds 2^d nodes; node i at level d has children 2i and 2i+1 at level d+1, so
the leaves come out in left-to-right order. The kernel matrix follows the package convention, K[out, in] =
K(child = u_out | parent = u_in).

Messages (all normalised to unit quadrature mass; the constants are kept for the evidence):
    lam_c(a_c)   everything below node c, as a function of c's value: the noise term at a leaf, the product of the two
                 children's upward messages at an internal node
    up_c(a_p)    = int K(a_c | a_p) lam_c(a_c) da_c           message from c to its parent p
    pi_c(a_c)    everything NOT below c, as a function of c's value (the root's is mu)
    pi_c(a_c)    = int K(a_c | a_p) pi_p(a_p) up_sibling(a_p) da_p
The posterior of a leaf is pi * lam; the pair posterior of a link (p, c), which is what EM needs, is

    p(a_p = u_i, a_c = u_j | x)  propto  [pi_p(u_i) up_sibling(u_i)] K[j, i] lam_c(u_j).

Everything is vectorised over a batch of trees and over the nodes of a level.
"""
from __future__ import annotations

import numpy as np

from markov_score.em import ExpectedStatistics


def n_levels(n_leaves: int) -> int:
    depth = int(round(np.log2(n_leaves)))
    if 2 ** depth != n_leaves or depth < 1:
        raise ValueError(f"the number of leaves must be a power of two (>= 2), got {n_leaves}")
    return depth


def sample_leaves(rho: float, noise, rng: np.random.Generator, n: int, depth: int) -> np.ndarray:
    """n trees: root ~ N(0, 1), child = rho * parent + noise(rng, shape). Returns the leaves, shape (n, 2^depth)."""
    a = rng.standard_normal((n, 1))
    for _ in range(depth):
        a = np.repeat(a, 2, axis=1)
        a = rho * a + noise(rng, a.shape)
    return a


def laplace_noise(rho: float):
    b = float(np.sqrt((1.0 - rho ** 2) / 2.0))
    return lambda rng, shape: rng.laplace(0.0, b, size=shape)


def gaussian_noise(rho: float):
    s = float(np.sqrt(1.0 - rho ** 2))
    return lambda rng, shape: s * rng.standard_normal(shape)


def leaf_covariance(rho: float, depth: int) -> np.ndarray:
    """Covariance of the leaves when every node has unit variance: rho^(2h), h the height of the lowest common ancestor."""
    i = np.arange(2 ** depth)
    x = i[:, None] ^ i[None, :]
    h = np.where(x > 0, np.floor(np.log2(np.maximum(x, 1))) + 1, 0)
    return rho ** (2.0 * h)


# ---------------------------------------------------------------------------------------- the two sweeps

def _likelihood(X, grid, alpha, delta):
    z = X[:, :, None] - alpha * grid[None, None, :]
    log_ell = -0.5 * z ** 2 / delta
    shift = log_ell.max(axis=2)
    return np.exp(log_ell - shift[:, :, None]), shift


def _sweeps(K, w, mu, ell):
    """Upward and downward messages for one chunk of trees. Returns lam, cav (lists over levels), pi at the leaves and
    the summed log normalisers of the upward messages; cav[d] is pi_parent * up_sibling for every node of level d."""
    B, n_leaves, N = ell.shape
    D = n_levels(n_leaves)
    lam, up = [None] * (D + 1), [None] * (D + 1)
    lam[D] = ell
    log_c = np.zeros(B)
    for d in range(D, 0, -1):
        u = ((lam[d].reshape(-1, N) * w) @ K).reshape(B, -1, N)
        c = u @ w
        if not np.all(np.isfinite(c)) or np.any(c <= 0.0):
            raise FloatingPointError(f"Tree upward message at level {d} lost all mass.")
        up[d] = u / c[:, :, None]
        log_c += np.log(c).sum(axis=1)
        lam[d - 1] = up[d][:, 0::2, :] * up[d][:, 1::2, :]
    pi = np.broadcast_to(mu[None, None, :], (B, 1, N))
    cav = [None] * (D + 1)
    for d in range(1, D + 1):
        sibling = up[d].reshape(B, -1, 2, N)[:, :, ::-1, :].reshape(B, -1, N)
        cav[d] = np.repeat(pi, 2, axis=1) * sibling
        dn = ((cav[d].reshape(-1, N) * w) @ K.T).reshape(B, -1, N)
        mass = dn @ w
        if not np.all(np.isfinite(mass)) or np.any(mass <= 0.0):
            raise FloatingPointError(f"Tree downward message at level {d} lost all mass.")
        pi = dn / mass[:, :, None]
    return lam, cav, pi, log_c


def tree_bp_batch(grid, weights, log_K, X, alpha: float, delta: float, log_mu=None, *, return_evidence: bool = False,
                  chunk: int | None = 128):
    """Posterior mean and variance of every leaf given the noisy leaves X (B, 2^D), by grid BP on the tree.

    Returns (means, variances), each (B, 2^D); with return_evidence=True a third value, log p(x) per tree under the grid
    model (all constants restored). `log_mu` is the root's log density on the grid (default: standard normal).
    """
    X = np.asarray(X, dtype=float)
    if chunk is not None and X.shape[0] > chunk:
        parts = [tree_bp_batch(grid, weights, log_K, X[s:s + chunk], alpha, delta, log_mu,
                               return_evidence=return_evidence, chunk=None) for s in range(0, X.shape[0], chunk)]
        return tuple(np.concatenate([p[i] for p in parts], axis=0) for i in range(len(parts[0])))
    grid, w = np.asarray(grid, dtype=float), np.asarray(weights, dtype=float)
    K = np.exp(np.asarray(log_K, dtype=float))
    mu = np.exp(-0.5 * grid ** 2 - 0.5 * np.log(2.0 * np.pi) if log_mu is None else np.asarray(log_mu, dtype=float))
    ell, shift = _likelihood(X, grid, alpha, delta)
    lam, _, pi, log_c = _sweeps(K, w, mu, ell)
    raw = pi * ell
    mass = raw @ w
    if not np.all(np.isfinite(mass)) or np.any(mass <= 0.0):
        raise FloatingPointError("Tree leaf belief lost all mass.")
    bel = raw / mass[:, :, None]
    means = bel @ (grid * w)
    variances = bel @ (grid ** 2 * w) - means ** 2
    if not return_evidence:
        return means, variances
    root = (lam[0][:, 0, :] * mu[None, :]) @ w
    log_ev = np.log(root) + log_c + shift.sum(axis=1) + X.shape[1] * (-0.5 * np.log(2.0 * np.pi * delta))
    return means, variances, log_ev


def tree_e_step(grid, weights, log_K, X, alpha: float, delta: float, log_mu=None, chunk: int = 128) -> ExpectedStatistics:
    """The E-step on the tree: expected transition mass over all parent-child links of all trees.

    xi[k, j] is the posterior mass on parent = u_j, child = u_k, summed over links and trees (it sums to the number of
    links), exactly the object em.e_step returns for a chain, so every kernel's m_step runs on it unchanged. site1 is
    the posterior of the root.
    """
    X = np.asarray(X, dtype=float)
    grid, w = np.asarray(grid, dtype=float), np.asarray(weights, dtype=float)
    K = np.exp(np.asarray(log_K, dtype=float))
    N = len(grid)
    mu = np.exp(-0.5 * grid ** 2 - 0.5 * np.log(2.0 * np.pi) if log_mu is None else np.asarray(log_mu, dtype=float))
    C = np.zeros((N, N))
    site1 = np.zeros(N)
    log_ev = 0.0
    for s in range(0, X.shape[0], chunk):
        Xc = X[s:s + chunk]
        ell, shift = _likelihood(Xc, grid, alpha, delta)
        lam, cav, _, log_c = _sweeps(K, w, mu, ell)
        for d in range(1, len(lam)):
            G = (lam[d] * w).reshape(-1, N)                 # child side, a function of the child's value
            F = (cav[d] * w).reshape(-1, N)                 # parent side, a function of the parent's value
            Z = ((G @ K) * F).sum(axis=1)
            if not np.all(np.isfinite(Z)) or np.any(Z <= 0.0):
                raise FloatingPointError(f"Tree pair posterior at level {d} lost all mass.")
            C += (G / Z[:, None]).T @ F
        root = lam[0][:, 0, :] * mu[None, :] * w[None, :]
        mass = root.sum(axis=1)
        site1 += (root / mass[:, None]).sum(axis=0)
        log_ev += float((np.log(mass) + log_c + shift.sum(axis=1)).sum()
                        + Xc.size * (-0.5 * np.log(2.0 * np.pi * delta)))
    n_leaves = X.shape[1]
    return ExpectedStatistics(xi=C * K, site1=site1, log_evidence=log_ev, n_edges=X.shape[0] * (2 * n_leaves - 2),
                              n_chains=X.shape[0])


def tree_e_step_multi(grid, weights, log_K, groups, log_mu=None, chunk: int = 128) -> ExpectedStatistics:
    """E-step over several noise levels: `groups` is a list of (X, alpha, delta), as em.e_step_multi takes."""
    total = None
    for X, alpha, delta in groups:
        if len(X) == 0:
            continue
        st = tree_e_step(grid, weights, log_K, X, alpha, delta, log_mu, chunk)
        total = st if total is None else total + st
    if total is None:
        raise ValueError("tree_e_step_multi: no data")
    return total


def fit_tree_em(kernel, grid, weights, groups, n_iters: int, checkpoints=None, log_mu=None, chunk: int = 128):
    """EM for the kernel through tree BP. Returns (kernel after n_iters updates, evidence trace, {iteration: kernel}).

    trace[it] is the evidence of the training leaves under the kernel BEFORE update it+1, so it must never decrease
    (up to the generalised M-steps' tolerance); saved[it] is the kernel after `it` updates, saved[0] the start.
    """
    import time

    checkpoints = set(checkpoints or ())
    saved, trace, seconds = {}, [], []
    cur = kernel
    for it in range(n_iters + 1):
        if it in checkpoints:
            saved[it] = cur
        if it == n_iters:
            break
        t0 = time.perf_counter()
        mu = log_mu(cur) if callable(log_mu) else log_mu
        stats = tree_e_step_multi(grid, weights, cur.log_transition_matrix(grid), groups, mu, chunk)
        trace.append(stats.log_evidence)
        cur = cur.m_step(stats, grid)
        seconds.append(time.perf_counter() - t0)
    saved.setdefault(n_iters, cur)
    return cur, {"log_evidence": trace, "seconds": seconds, "n_edges": stats.n_edges if n_iters else 0}, saved
