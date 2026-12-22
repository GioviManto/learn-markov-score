"""An order-q hidden Markov model with Gaussian emissions: the discrete-state arm of E102.

    z_t in {0..C-1},   P(z_t | z_{t-q}, ..., z_{t-1}) = T[z_{t-q}, ..., z_{t-1}, z_t],   a_t | z_t ~ N(mu_z, s2_z),

observed either clean (a itself, for the fit) or through x_t = alpha a_t + sqrt(Delta) xi_t, under which
x_t | z_t ~ N(alpha mu_z, alpha^2 s2_z + Delta). The chain is first order in the expanded state s_t = (z_{t-q+1}, ..., z_t)
(C^q values), and each step shares q - 1 coordinates, so a forward or backward update is one batched matmul over the
shared coordinates: C^(q+1) operations per site and chain.

Arrays: T has shape (C,)*q + (C,), normalised over the last axis; pi (C,)*q is the law of (z_0, ..., z_{q-1}). Messages
are rescaled per chain at every site (the scales give the log-likelihood). Chains are processed in chunks.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

CHUNK_BYTES = 1e9


@dataclass(frozen=True)
class OrderHMM:
    T: np.ndarray
    pi: np.ndarray
    mu: np.ndarray
    s2: np.ndarray

    @property
    def C(self) -> int:
        return len(self.mu)

    @property
    def q(self) -> int:
        return self.pi.ndim

    @property
    def n_params(self) -> int:
        C, q = self.C, self.q
        return C ** q * (C - 1) + (C ** q - 1) + 2 * C

    @classmethod
    def init(cls, A, C: int, q: int, rng: np.random.Generator, concentration: float = 50.0) -> "OrderHMM":
        a = np.asarray(A, dtype=float).ravel()
        mu = np.quantile(a, (np.arange(C) + 0.5) / C)
        gap = np.diff(mu).mean() if C > 1 else a.std()
        T = rng.dirichlet(np.full(C, concentration), size=C ** q).reshape((C,) * q + (C,))
        return cls(T=T, pi=np.full((C,) * q, 1.0 / C ** q), mu=mu, s2=np.full(C, gap ** 2))


def _emissions(model: OrderHMM, X, alpha: float, delta: float):
    """e[b, t, z] = N(x_bt; alpha mu_z, alpha^2 s2_z + delta), max-rescaled per (b, t); returns (e, log shift)."""
    v = alpha ** 2 * model.s2 + delta
    lp = -0.5 * (X[:, :, None] - alpha * model.mu) ** 2 / v - 0.5 * np.log(2 * np.pi * v)
    m = lp.max(axis=2, keepdims=True)
    return np.exp(lp - m), m[..., 0]


def _forward_backward(model: OrderHMM, e: np.ndarray, want_xi: bool):
    """Scaled forward-backward on the expanded state. e (B, L, C). Returns gamma_z (B, L, C), log c (B, L - q + 1),
    the expected transition counts (shape of T, if want_xi) and the expected first-state counts (shape of pi)."""
    B, L, C = e.shape
    q = model.q
    if L < q:
        raise ValueError("chains must have at least q sites")
    R = C ** (q - 1)
    T3 = model.T.reshape(C, R, C)                              # [o, r, z']: old coordinate, shared coordinates, new
    # alpha at site q-1: pi(s) prod_{k < q} e_k(z_k)
    f = np.broadcast_to(model.pi, (B,) + model.pi.shape).copy()
    for k in range(q):
        f *= e[:, k].reshape((B,) + (1,) * k + (C,) + (1,) * (q - 1 - k))
    f = f.reshape(B, C ** q)
    c0 = f.sum(axis=1)
    f /= c0[:, None]
    fw = [f]
    logc = [np.log(c0)]
    for t in range(q, L):
        g = np.matmul(np.transpose(f.reshape(B, C, R), (2, 0, 1)), np.transpose(T3, (1, 0, 2)))   # (r, b, z')
        g = np.transpose(g, (1, 0, 2)).reshape(B, C ** q) * np.tile(e[:, t], (1, R))
        c = g.sum(axis=1)
        g /= c[:, None]
        fw.append(g)
        logc.append(np.log(c))
        f = g
    n_steps = len(fw)
    gamma_z = np.empty((B, L, C))
    xi = np.zeros((C, R, C)) if want_xi else None
    bk = np.ones((B, C ** q))
    first = None
    for idx in range(n_steps - 1, -1, -1):
        t = idx + q - 1
        post = fw[idx] * bk
        post /= post.sum(axis=1, keepdims=True)
        gamma_z[:, t] = post.reshape(B, R, C).sum(axis=1)
        if idx == 0:
            first = post.reshape((B,) + (C,) * q)
            for k in range(q - 1):
                gamma_z[:, k] = first.sum(axis=tuple(1 + j for j in range(q) if j != k))
        if idx > 0:
            nb = (np.tile(e[:, t], (1, R)) * bk / np.exp(logc[idx])[:, None]).reshape(B, R, C)   # e_{t} beta_t / c_t
            fprev = fw[idx - 1].reshape(B, C, R)
            if want_xi:
                # sum_b fprev[b, o, r] nb[b, r, z'] : batched over r
                xi += np.transpose(np.matmul(np.transpose(fprev, (2, 1, 0)), np.transpose(nb, (1, 0, 2))), (1, 0, 2))
            bk = np.transpose(np.matmul(np.transpose(nb, (1, 0, 2)), np.transpose(T3, (1, 2, 0))), (1, 2, 0))
            bk = bk.reshape(B, C ** q)                          # [b, (o, r)] = sum_z' T[o, r, z'] nb[b, r, z']
    if want_xi:
        xi = xi * T3
    return gamma_z, np.stack(logc, axis=1), xi, first.sum(axis=0)


def _chunks(model: OrderHMM, B: int, L: int) -> int:
    return max(1, int(CHUNK_BYTES // (L * model.C ** model.q * 8 * 3)))


def log_likelihood(model: OrderHMM, A) -> float:
    """Total clean log-likelihood of chains A (B, L)."""
    A = np.asarray(A, dtype=float)
    tot, step = 0.0, _chunks(model, *A.shape)
    for s in range(0, len(A), step):
        e, shift = _emissions(model, A[s:s + step], 1.0, 0.0)
        _, logc, _, _ = _forward_backward(model, e, want_xi=False)
        tot += float(logc.sum() + shift.sum())
    return tot


def em_step(model: OrderHMM, A, pseudo: float = 1e-3, var_floor: float = 1e-4):
    """One Baum-Welch update on clean chains A (B, L). Returns (new model, log-likelihood of the OLD model)."""
    A = np.asarray(A, dtype=float)
    C, q = model.C, model.q
    xi = np.zeros((C, C ** (q - 1), C))
    first = np.zeros((C,) * q)
    s0 = np.zeros(C); s1 = np.zeros(C); s2 = np.zeros(C)
    ll, step = 0.0, _chunks(model, *A.shape)
    for s in range(0, len(A), step):
        Ab = A[s:s + step]
        e, shift = _emissions(model, Ab, 1.0, 0.0)
        g, logc, x, f = _forward_backward(model, e, want_xi=True)
        ll += float(logc.sum() + shift.sum())
        xi += x
        first += f
        s0 += g.sum(axis=(0, 1))
        s1 += np.einsum("btz,bt->z", g, Ab)
        s2 += np.einsum("btz,bt->z", g, Ab ** 2)
    T = (xi + pseudo).reshape((C,) * q + (C,))
    T = T / T.sum(axis=-1, keepdims=True)
    pi = (first + pseudo) / (first + pseudo).sum()
    mu = s1 / np.maximum(s0, 1e-300)
    var = np.maximum(s2 / np.maximum(s0, 1e-300) - mu ** 2, var_floor)
    return OrderHMM(T=T, pi=pi, mu=mu, s2=var), ll


def posterior_means(model: OrderHMM, X, alpha: float, delta: float) -> np.ndarray:
    """E[a_t | x] for noisy chains X (B, L)."""
    X = np.asarray(X, dtype=float)
    out = np.empty_like(X)
    gain = alpha * model.s2 / (alpha ** 2 * model.s2 + delta)
    step = _chunks(model, *X.shape)
    for s in range(0, len(X), step):
        Xb = X[s:s + step]
        e, _ = _emissions(model, Xb, alpha, delta)
        g, _, _, _ = _forward_backward(model, e, want_xi=False)
        cond = model.mu + gain * (Xb[:, :, None] - alpha * model.mu)                  # E[a | z, x], (b, t, z)
        out[s:s + step] = np.sum(g * cond, axis=2)
    return out


def fit_em(model: OrderHMM, A, V, checkpoints, max_iter: int, tol: float = 1e-9, **kw):
    """EM from `model` on clean chains A; at every checkpoint (and at a stop on `tol`), the held-out clean log-likelihood
    on V. Returns (selected model, info)."""
    ck = sorted(int(c) for c in checkpoints)
    best, curve, prev, it, stop = (-np.inf, None, None), {}, -np.inf, 0, "max_iter"
    cur = model
    while True:
        if it in ck or it == max_iter:
            vll = log_likelihood(cur, V) / np.asarray(V).size
            curve[it] = vll
            if vll > best[0]:
                best = (vll, it, cur)
        if it >= max_iter:
            break
        nxt, ll = em_step(cur, A, **kw)
        if np.isfinite(prev) and abs(ll - prev) <= tol * abs(prev):
            stop = f"tol at {it}"
            vll = log_likelihood(cur, V) / np.asarray(V).size
            curve[it] = vll
            if vll > best[0]:
                best = (vll, it, cur)
            break
        prev, cur, it = ll, nxt, it + 1
    return best[2], {"checkpoint": best[1], "val_ll": best[0], "stop": stop, "iters": it,
                     "val_curve": ";".join(f"{k}:{v:.5f}" for k, v in sorted(curve.items()))}


def with_params(model: OrderHMM, **kw) -> OrderHMM:
    return replace(model, **kw)
