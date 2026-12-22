"""Particle smoothing for the coupled vector chain (markov_score.coupled_chain), the particle arm of E103.

Forward: a fully adapted particle filter. Given the component signs z, the transition is Gaussian and so is the noise
x_t = alpha a_t + sqrt(delta) xi_t, hence

    p(x_t | a_{t-1}) = 2^-d sum_z N(x_t; alpha m_z(a_{t-1}), S),     S = alpha^2 Sigma + delta I,
    p(a_t | a_{t-1}, z, x_t) = N(m_z + Kg (x_t - alpha m_z), Sigma - alpha Kg Sigma),   Kg = alpha Sigma S^-1,

with m_z(a) = rho a + q M_V C z and Sigma = q^2 S_V^2 C C^T. Each site resamples ancestors in proportion to
p(x_t | a_{t-1}) (multinomial), draws z from its posterior and a_t from the Gaussian above: the new particles are equally
weighted draws from p(a_t | x_1..t). The particles of site 1 are one adapted step from `burn` unobserved transitions
from a_0 = 0.

Backward: forward-filtering backward-smoothing marginal weights (O(M^2) per site). With equal filtering weights,

    W_{t|L}(i) = sum_j W_{t+1|L}(j) K(a_{t+1}^j | a_t^i) / sum_k K(a_{t+1}^j | a_t^k),

and log K is the factorised two-component density of coupled_chain (its constants cancel in the ratio).
"""
from __future__ import annotations

import itertools

import numpy as np

from markov_score.coupled_chain import M_V, S_V, coupling_matrix

PAIR_ENTRIES = 8_000_000          # rows of the M x M backward matrix are processed in blocks of this many entries
WHOLE_ENTRIES = 300_000_000       # up to this M^2 the float32 matrix is kept whole (one pass, 1.2 GB); above, two passes


class _Model:
    def __init__(self, d, rho, lam, alpha, delta):
        self.d, self.rho, self.lam, self.alpha, self.delta = d, rho, lam, alpha, delta
        self.q = np.sqrt(1.0 - rho ** 2)
        self.beta = np.sqrt(1.0 - lam ** 2)
        C = coupling_matrix(d, lam)
        self.signs = np.array(list(itertools.product((-1.0, 1.0), repeat=d)))           # (2^d, d)
        self.shift = self.q * M_V * self.signs @ C.T                                    # (2^d, d)
        self.Sigma = (self.q * S_V) ** 2 * C @ C.T
        S = alpha ** 2 * self.Sigma + delta * np.eye(d)
        self.S_inv = np.linalg.inv(S)
        self.S_logdet = float(np.linalg.slogdet(S)[1])
        self.Kg = alpha * self.Sigma @ self.S_inv
        self.P_chol = np.linalg.cholesky(self.Sigma - alpha * self.Kg @ self.Sigma)
        self.Sig_chol = np.linalg.cholesky(self.Sigma)

    def step_free(self, rng, a):
        z = rng.integers(0, len(self.signs), size=len(a))
        return self.rho * a + self.shift[z] + rng.standard_normal(a.shape) @ self.Sig_chol.T

    def step_adapted(self, rng, a, x):
        """One fully adapted site: a (M, d) equally weighted at t-1, x (d,). Returns (M, d) at t, equally weighted."""
        mz = self.rho * a[:, None, :] + self.shift[None]                               # (M, 2^d, d)
        r = x - self.alpha * mz
        lp = -0.5 * np.einsum("mzi,ij,mzj->mz", r, self.S_inv, r)                       # log N up to constants
        lw = np.logaddexp.reduce(lp, axis=1)
        p = np.exp(lw - lw.max())
        anc = rng.choice(len(a), size=len(a), p=p / p.sum())
        pz = np.exp(lp[anc] - lw[anc, None])
        cz = np.cumsum(pz, axis=1)
        z = np.minimum((cz < rng.random((len(a), 1)) * cz[:, -1:]).sum(axis=1), len(self.signs) - 1)
        m = mz[anc, z] + r[anc, z] @ self.Kg.T
        return m + rng.standard_normal(a.shape) @ self.P_chol.T

    def log_k_pairs(self, a0, a1):
        """log K(a1[j] | a0[i]) up to a constant, (len(a0), len(a1)), float64, by the factorised form."""
        e = (a1[None, :, :] - self.rho * a0[:, None, :]) / self.q                       # (i, j, d)
        out = np.zeros(e.shape[:2])
        prev = None
        for c in range(self.d):
            r = e[..., c] if c == 0 else (e[..., c] - self.lam * prev) / self.beta
            out += -0.5 * (r * r + M_V ** 2) / S_V ** 2 + np.logaddexp(r * (M_V / S_V ** 2), -r * (M_V / S_V ** 2))
            prev = e[..., c]
        return out

    def k_pairs(self, a0, a1):
        """K(a1[j] | a0[i]) up to a constant factor, float32, each coordinate's density written as
        exp(-(|r| - m)^2 / 2 s^2) (1 + exp(-2 |r| m / s^2)) / 2 <= 1, so the product cannot overflow."""
        a0 = a0.astype(np.float32)
        a1 = a1.astype(np.float32)
        acc = np.zeros((len(a0), len(a1)), dtype=np.float32)
        prod = np.ones_like(acc)
        prev = None
        for c in range(self.d):
            e = a1[None, :, c] - np.float32(self.rho) * a0[:, None, c]
            e *= np.float32(1.0 / self.q)
            if c == 0:
                u = np.abs(e)
            else:
                u = e - np.float32(self.lam) * prev
                np.abs(u, out=u)
                u *= np.float32(1.0 / self.beta)
            prev = e
            v = u - np.float32(M_V)
            v *= v
            acc += v
            u *= np.float32(-2.0 * M_V / S_V ** 2)
            np.exp(u, out=u)
            u += np.float32(1.0)
            prod *= u
        acc *= np.float32(-0.5 / S_V ** 2)
        np.exp(acc, out=acc)
        acc *= prod
        return acc


def _backward_weights_log(mod, a0, a1, W, block):
    """The float64 log-domain version (fallback when a float32 column sum underflows)."""
    M = len(a0)
    top = np.full(len(a1), -np.inf)
    for s in range(0, M, block):
        top = np.maximum(top, mod.log_k_pairs(a0[s:s + block], a1).max(axis=0))
    col = np.zeros(len(a1))
    for s in range(0, M, block):
        col += np.exp(mod.log_k_pairs(a0[s:s + block], a1) - top).sum(axis=0)
    v = W / col
    Wn = np.concatenate([np.exp(mod.log_k_pairs(a0[s:s + block], a1) - top) @ v for s in range(0, M, block)])
    return Wn / Wn.sum()


def _backward_weights(mod, a0, a1, W, block):
    """W_{t|L} on the particles a0 of site t from W_{t+1|L} on the particles a1 of site t + 1."""
    M = len(a0)
    if M * len(a1) <= WHOLE_ENTRIES:
        K = np.empty((M, len(a1)), dtype=np.float32)
        for s in range(0, M, block):
            K[s:s + block] = mod.k_pairs(a0[s:s + block], a1)
        col = K.sum(axis=0, dtype=np.float64)
        if np.any(col <= 0) or not np.all(np.isfinite(col)):
            return _backward_weights_log(mod, a0, a1, W, block)
        Wn = (K @ (W / col).astype(np.float32)).astype(np.float64)
    else:
        col = np.zeros(len(a1))
        for s in range(0, M, block):
            col += mod.k_pairs(a0[s:s + block], a1).sum(axis=0, dtype=np.float64)
        if np.any(col <= 0) or not np.all(np.isfinite(col)):
            return _backward_weights_log(mod, a0, a1, W, block)
        v = (W / col).astype(np.float32)
        Wn = np.concatenate([mod.k_pairs(a0[s:s + block], a1) @ v for s in range(0, M, block)]).astype(np.float64)
    return Wn / Wn.sum()


def smooth_means(X, alpha, delta, rho, lam, n_particles, rng, burn=100):
    """Posterior means E[a_t | x], shape (B, L, d), for noisy chains X (B, L, d), by FFBSm."""
    X = np.asarray(X, dtype=float)
    B, L, d = X.shape
    mod = _Model(d, rho, lam, alpha, delta)
    M = int(n_particles)
    out = np.empty((B, L, d))
    block = max(1, PAIR_ENTRIES // M)
    for b in range(B):
        a = np.zeros((M, d))
        for _ in range(burn):
            a = mod.step_free(rng, a)
        parts = []
        for t in range(L):
            a = mod.step_adapted(rng, a, X[b, t])
            parts.append(a)
        W = np.full(M, 1.0 / M)
        out[b, L - 1] = W @ parts[L - 1]
        for t in range(L - 2, -1, -1):
            W = _backward_weights(mod, parts[t], parts[t + 1], W, block)
            out[b, t] = W @ parts[t]
    return out
