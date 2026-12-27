"""A global correction of a first-order kernel from the data's autocorrelation (E155).

The chain fixes the law of neighbours; its autocorrelation at larger distances follows from it and may be wrong. Let m and C be the
mean and the covariance of the sites under the chain, and g(r) the gap between the data's second moment at distance r, taken around
m, and the chain's. The corrected noise prediction is BP's plus the difference of two linear denoisers,

    eps(x, t) = eps_BP(x, t) + sqrt(Delta) [ (Sigma_t + alpha^2 G)^-1 - Sigma_t^-1 ] (x - alpha m),
    Sigma_t = alpha^2 (C + sigma^2 I) + Delta I,     G_ij = g(|i - j|).

It is exact when data and chain are Gaussian, and zero when the gap is zero. The gap is averaged inside octave bins of the distance.
"""
from __future__ import annotations

import numpy as np

from .noising import alpha_delta

BINS = ((0, 0), (1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 31))


def chain_moments(grid, w, log_k, log_mu, d: int):
    """Mean (d,) and covariance (d, d) of the first d sites of the chain, on the grid; log_mu None is the standard normal, as in BP."""
    lm = -0.5 * grid**2 if log_mu is None else np.asarray(log_mu, float)
    p = np.exp(lm - lm.max())
    p = p / (w @ p)
    K = np.exp(log_k)                                                                    # K[i, j] = K(grid_i | grid_j)
    K = K / (w @ K)
    ahead = [np.asarray(grid, float)]                                                    # E[a_{k+j} | a_k] on the grid
    for _ in range(d - 1):
        ahead.append((w[:, None] * K).T @ ahead[-1])
    m, S = np.empty(d), np.empty((d, d))
    for i in range(d):
        m[i] = p @ (w * grid)
        for j in range(d - i):
            S[i, i + j] = S[i + j, i] = p @ (w * grid * ahead[j])
        p = K @ (w * p)
    return m, S - np.outer(m, m)


def binned_gap(A, m, C, s2: float = 0.0, bins=BINS) -> np.ndarray:
    """One number per bin: the training sequences' second moment around m minus the model's, averaged over the pairs of the bin.
    s2: mean measurement variance of the training sequences, part of the model at distance 0."""
    d = len(m)
    Z = np.asarray(A, float) - m
    M = Z.T @ Z / len(Z) - C - s2 * np.eye(d)
    out = []
    for lo, hi in bins:
        v = [np.diagonal(M, r) for r in range(lo, min(hi, d - 1) + 1)]
        out.append(float(np.concatenate(v).mean()) if v else 0.0)
    return np.array(out)


def gap_matrix(g, d: int, reach: int | None = None, bins=BINS) -> np.ndarray:
    """The Toeplitz matrix of the gap; reach: how many bins are kept, nearest first (None: all; 0: none)."""
    v = np.zeros(d)
    for b, (lo, hi) in enumerate(bins[:len(bins) if reach is None else int(reach)]):
        v[lo:hi + 1] = g[b]
    return v[np.abs(np.subtract.outer(np.arange(d), np.arange(d)))]


def correction_matrix(C, G, s2: float, t: float) -> np.ndarray:
    """sqrt(Delta) [ (alpha^2 psd(C + s2 I + G) + Delta I)^-1 - (alpha^2 (C + s2 I) + Delta I)^-1 ]; psd: negative eigenvalues set to 0."""
    al, de = alpha_delta(t)
    if not np.any(G):
        return np.zeros_like(C)
    eye = np.eye(len(C))
    base = C + s2 * eye
    lam, U = np.linalg.eigh(base + G)
    q = (U / (al * al * np.maximum(lam, 0.0) + de)) @ U.T
    return np.sqrt(de) * (q - np.linalg.inv(al * al * base + de * eye))


def correction(X, t: float, m, C, G, S=0.0) -> np.ndarray:
    """What is added to BP's noise prediction for rows X at level t; S: measurement sd per row (or one number)."""
    al, _ = alpha_delta(t)
    S = np.broadcast_to(np.asarray(S, float), (len(X),))
    out = np.empty_like(np.asarray(X, float))
    for s in np.unique(S):
        ix = S == s
        out[ix] = (X[ix] - al * m) @ correction_matrix(C, G, float(s) ** 2, t)
    return out
