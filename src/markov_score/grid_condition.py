"""Conditioning a grid Markov chain on per-site evidence: posterior marginals and exact conditional samples (E112).

The chain lives on a grid u_1 .. u_G with quadrature weights w: first-site density mu(u), kernel K(u_i | u_j) with
log_K[i, j] = log K(u_i | u_j) (each column a density under w). Evidence E[b, k, i] >= 0 multiplies the prior at site k
of sequence b: a Gaussian likelihood for a noisy observation, a tent on the two neighbouring grid points for a site
observed exactly, ones for a site with no information. Then

    posterior_means   E[a_k | evidence] for every site, by forward-backward (scaled messages)
    sample            exact draws of the whole path given the evidence (forward filtering, backward sampling)

Both are exact on the grid; the only approximation is the grid itself.
"""
from __future__ import annotations

import numpy as np


def transition(log_K: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """P[i, j] = probability of moving to u_i from u_j: K(u_i | u_j) w_i, columns renormalised to one."""
    P = np.exp(log_K - log_K.max(axis=0, keepdims=True)) * weights[:, None]
    return P / P.sum(axis=0, keepdims=True)


def first_site(log_mu: np.ndarray, weights: np.ndarray) -> np.ndarray:
    p = np.exp(log_mu - log_mu.max()) * weights
    return p / p.sum()


def gaussian_evidence(grid: np.ndarray, x: np.ndarray, scale: float | np.ndarray, var: float | np.ndarray) -> np.ndarray:
    """E[..., i] = exp(-(x - scale u_i)^2 / (2 var)), rescaled so the largest entry of each site is one. x (B, L);
    scale and var broadcast against x."""
    x = np.asarray(x, float)[..., None]
    sc = np.asarray(scale, float)[..., None] if np.ndim(scale) else scale
    v = np.asarray(var, float)[..., None] if np.ndim(var) else var
    ll = -((x - sc * grid) ** 2) / (2.0 * v)
    return np.exp(ll - ll.max(axis=-1, keepdims=True))


def tent_evidence(grid: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Exact observation of a value a between grid points: linear-interpolation weights on the two neighbours."""
    a = np.clip(np.asarray(a, float), grid[0], grid[-1])
    j = np.clip(np.searchsorted(grid, a) - 1, 0, len(grid) - 2)
    f = (a - grid[j]) / (grid[j + 1] - grid[j])
    E = np.zeros(a.shape + (len(grid),))
    np.put_along_axis(E, j[..., None], (1.0 - f)[..., None], axis=-1)
    np.put_along_axis(E, (j + 1)[..., None], f[..., None], axis=-1)
    return E


def _forward(P, E, p0):
    B, L, G = E.shape
    alpha = np.empty((B, L, G))
    a = E[:, 0] * p0
    alpha[:, 0] = a / a.sum(axis=1, keepdims=True)
    for k in range(1, L):
        a = E[:, k] * (alpha[:, k - 1] @ P.T)
        alpha[:, k] = a / a.sum(axis=1, keepdims=True)
    return alpha


def posterior_marginals(P: np.ndarray, E: np.ndarray, p0: np.ndarray) -> np.ndarray:
    """(B, L, G) posterior probabilities of each grid point at each site."""
    alpha = _forward(P, E, p0)
    B, L, G = E.shape
    post = np.empty_like(alpha)
    beta = np.ones((B, G))
    post[:, -1] = alpha[:, -1]
    for k in range(L - 2, -1, -1):
        beta = (E[:, k + 1] * beta) @ P
        beta /= beta.sum(axis=1, keepdims=True)
        q = alpha[:, k] * beta
        post[:, k] = q / q.sum(axis=1, keepdims=True)
    return post


def posterior_means(grid: np.ndarray, P: np.ndarray, E: np.ndarray, p0: np.ndarray) -> np.ndarray:
    return posterior_marginals(P, E, p0) @ grid


def sample(grid: np.ndarray, P: np.ndarray, E: np.ndarray, p0: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """(B, L) exact draws of the path given the evidence: forward filtering, backward sampling."""
    alpha = _forward(P, E, p0)
    B, L, G = E.shape
    idx = np.empty((B, L), dtype=np.int64)

    def draw(p):
        c = np.cumsum(p, axis=1)
        return (c < rng.random(len(p))[:, None] * c[:, -1:]).sum(axis=1).clip(0, G - 1)
    idx[:, -1] = draw(alpha[:, -1])
    for k in range(L - 2, -1, -1):
        idx[:, k] = draw(alpha[:, k] * P[idx[:, k + 1], :])
    return grid[idx]
