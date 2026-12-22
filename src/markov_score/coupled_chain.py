"""The coupled vector chain of E103 and its true kernels.

    a_t^c = rho a_{t-1}^c + q e_t^c,        q = sqrt(1 - rho^2),
    e_t^1 = v_t^1,   e_t^c = lam e_t^{c-1} + beta v_t^c  (c >= 2, beta = sqrt(1 - lam^2)),
    v iid 0.5 N(-M_V, S_V^2) + 0.5 N(M_V, S_V^2),   M_V^2 + S_V^2 = 1.

Every coordinate is stationary with unit variance and corr(e^c, e^{c-1}) = lam. In matrix form e = C v with C lower
triangular, C[c, k] = lam^(c-k) beta_k (beta_1 = 1), so given the component signs z in {-1, 1}^d the transition is
Gaussian: a_t | a_{t-1}, z ~ N(rho a_{t-1} + q M_V C z, q^2 S_V^2 C C^T).

Grid kernels follow vector_tree_bp's conventions: log_f1[x, y] = log k_1(u_x | u_y) and
log_fc[i, j, k, l] = log k_c(u_l | a_{t-1}^{c-1} = u_i, a_t^{c-1} = u_j, a_{t-1}^c = u_k), each normalised over its output
with the trapezoid weights.
"""
from __future__ import annotations

import itertools

import numpy as np

M_V, S_V = 0.8, 0.6


def coupling_matrix(d: int, lam: float) -> np.ndarray:
    beta = np.sqrt(1.0 - lam ** 2)
    C = np.zeros((d, d))
    for c in range(d):
        for k in range(c + 1):
            C[c, k] = lam ** (c - k) * (1.0 if k == 0 else beta)
    return C


def draw_v(rng: np.random.Generator, shape) -> np.ndarray:
    """The innovations' driving noise v, unit variance."""
    return M_V * rng.choice(np.array([-1.0, 1.0]), size=shape) + S_V * rng.standard_normal(shape)


def chain_from_v(v: np.ndarray, rho: float, lam: float, burn: int) -> np.ndarray:
    """v (n, burn + L, d) -> a (n, L, d), from a_0 = 0 with `burn` discarded sites."""
    n, T, d = v.shape
    e = v @ coupling_matrix(d, lam).T
    q = np.sqrt(1.0 - rho ** 2)
    a = np.zeros((n, T, d))
    prev = np.zeros((n, d))
    for t in range(T):
        prev = rho * prev + q * e[:, t]
        a[:, t] = prev
    return a[:, burn:]


def _log_mix(r: np.ndarray) -> np.ndarray:
    """log of the unit-variance two-component density of v at r (constants kept)."""
    a = -0.5 * ((r - M_V) / S_V) ** 2
    b = -0.5 * ((r + M_V) / S_V) ** 2
    return np.logaddexp(a, b) + np.log(0.5) - np.log(S_V * np.sqrt(2 * np.pi))


def _normalise(lk: np.ndarray, w: np.ndarray, axis: int) -> np.ndarray:
    m = lk.max(axis=axis, keepdims=True)
    shape = [1] * lk.ndim
    shape[axis] = len(w)
    return lk - m - np.log(np.sum(np.exp(lk - m) * w.reshape(shape), axis=axis, keepdims=True))


def log_f1(grid, w, rho: float) -> np.ndarray:
    q = np.sqrt(1.0 - rho ** 2)
    e = (grid[:, None] - rho * grid[None, :]) / q
    return _normalise(_log_mix(e), np.asarray(w), axis=0)


def log_fc(grid, w, rho: float, lam: float) -> np.ndarray:
    q, beta = np.sqrt(1.0 - rho ** 2), np.sqrt(1.0 - lam ** 2)
    g = np.asarray(grid, dtype=float)
    n = len(g)
    i, j, k, l = (g.reshape([n if a == b else 1 for b in range(4)]) for a in range(4))   # broadcast, not meshgrid
    r = ((l - rho * k) / q - lam * (j - rho * i) / q) / beta
    return _normalise(_log_mix(r), np.asarray(w), axis=3)


def marginal_components(c: int, lam: float):
    """Coordinate c's innovation e^c alone (c = 1, 2, ...): an exact mixture of 2^c Gaussians (means, sds), equal weights."""
    coef = coupling_matrix(c, lam)[c - 1]
    means = np.array([M_V * coef @ np.array(z) for z in itertools.product((-1.0, 1.0), repeat=c)])
    return means, np.full(len(means), S_V * np.sqrt(np.sum(coef ** 2)))


def log_marginal_kernel(grid, w, rho: float, lam: float, c: int) -> np.ndarray:
    """The true first-order kernel of coordinate c on its own, K[out, in], normalised over out."""
    q = np.sqrt(1.0 - rho ** 2)
    e = (grid[:, None] - rho * grid[None, :]) / q
    means, sds = marginal_components(c, lam)
    lp = -0.5 * ((e[..., None] - means) / sds) ** 2 - np.log(sds)
    m = lp.max(axis=-1, keepdims=True)
    lk = (m + np.log(np.mean(np.exp(lp - m), axis=-1, keepdims=True)))[..., 0]
    return _normalise(lk, np.asarray(w), axis=0)


def true_factors(grid, w, rho: float, lam: float, d: int):
    """(log_f1, [log_fc] * (d - 1)) of the true kernel: every k_c with c >= 2 is the same function."""
    f1 = log_f1(grid, w, rho)
    if d == 1:
        return f1, []
    fc = log_fc(grid, w, rho, lam)
    return f1, [fc] * (d - 1)
