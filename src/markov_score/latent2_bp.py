"""Exact grid BP for a two-dimensional latent chain s_t = (c_t, a_t) observed through a_t alone: E101's machinery.

The transition factorises as "c drives a":

    K((c', a') | (c, a)) = Kc(c' | c) Ka(a' | c, a),

so a message never has to range over pairs of 2-D states. The forward update

    f_t(c', a') = phi_t(a') sum_c w_c Kc(c' | c) [ sum_a w_a f_{t-1}(c, a) Ka(a' | c, a) ]

is, for each value of the previous c, one (B x Ga) @ (Ga x Ga) product, then one (Gc x Gc) @ (Gc x B Ga) product:
B Gc Ga (Ga + Gc) per site, not B Gc^2 Ga^2. The pair-state chain of markov_score.pair_bp is the other factorisation
(c' a deterministic copy of a); this one contains the two-stage calcium model (calcium c, indicator a) exactly.

Arrays. grid_c (Gc,), weights wc; grid_a (Ga,), weights wa (trapezoid). log_kc[k, j] = log Kc(c_k | c_j), each column j
normalised over k with wc. log_ka[k, j, i] = log Ka(a_k | c_j, a_i), each (j, i) normalised over k with wa. log_mu[j, i] =
log p(c_1 = c_j, a_1 = a_i), normalised with wc (x) wa. X (B, L) noisy observations x_t = alpha a_t + sqrt(delta) eps.

Messages are densities at the grid points, rescaled per chain at every site; the log of the product of the rescalings is
the log-likelihood up to a constant that depends on X and the grid only (the per-site max removed from the emission), so
it compares kernels on the same data. `tests/test_latent2_bp.py` checks every output against brute-force dense BP over the
Gc Ga states.

float32 and its limit. In float32 a window with a large one-step jump can lose all its mass (a forward message below
1e-38 everywhere). A window whose smallest per-site rescaling is below FLOAT32_LOW, or whose result is not finite, is
therefore recomputed in float64 from the kernel's unrounded values; the other windows keep the float32 recursion (E101's
amendment of 28 Dec 2026). In float64 nothing changes: a window without mass gives a result that is not finite.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

MEMORY_BYTES = 512e6
FLOAT32_LOW = 1e-28       # grid points lost below 1e-38 then weigh less than 1e-5 of any message
DTYPE = torch.float64


def normalise_kc(lk: np.ndarray, wc: np.ndarray) -> np.ndarray:
    """log Kc normalised over the new value k with the weights; a column with no mass on the grid becomes uniform."""
    with np.errstate(divide="ignore", invalid="ignore"):
        m = lk.max(axis=0, keepdims=True)
        z = m + np.log(np.einsum("kj,k->j", np.exp(lk - m), wc))[None]
    out = lk - z
    bad = ~np.isfinite(z[0])
    if bad.any():
        out[:, bad] = -np.log(np.sum(wc))
    return out


def normalise_ka(lk: np.ndarray, wa: np.ndarray) -> np.ndarray:
    """log Ka[k, j, i] normalised over k with the weights; an unreachable (j, i) becomes uniform."""
    with np.errstate(divide="ignore", invalid="ignore"):
        m = lk.max(axis=0, keepdims=True)
        z = m + np.log(np.einsum("kji,k->ji", np.exp(lk - m), wa))[None]
    out = lk - z
    bad = ~np.isfinite(z[0])
    if bad.any():
        out[:, bad] = -np.log(np.sum(wa))
    return out


@dataclass(frozen=True)
class Latent2:
    """The factorised kernel on the grid, as the torch arrays the recursions use."""
    gc: np.ndarray
    wc: np.ndarray
    ga: np.ndarray
    wa: np.ndarray
    kc: torch.Tensor        # [k, j] = Kc(c_k | c_j)
    ka: torch.Tensor        # [k, j, i] = Ka(a_k | c_j, a_i)
    dtype: torch.dtype = DTYPE
    full: "Latent2 | None" = None      # the same kernel in float64, unrounded; set when dtype is float32

    @classmethod
    def from_logs(cls, gc, wc, ga, wa, log_kc, log_ka, dtype: torch.dtype = DTYPE) -> "Latent2":
        """dtype float32 halves the cost of every recursion (E101 runs it); the stationary law, the E-step accumulators and
        the log-likelihood are kept in float64 either way."""
        kc = np.exp(normalise_kc(np.asarray(log_kc, float), wc))
        ka = np.exp(normalise_ka(np.asarray(log_ka, float), wa))
        grids = tuple(np.asarray(v, float) for v in (gc, wc, ga, wa))
        make = lambda dt, full=None: cls(*grids, torch.as_tensor(kc, dtype=dt), torch.as_tensor(ka, dtype=dt), dt, full)
        return make(dtype) if dtype == torch.float64 else make(dtype, make(torch.float64))

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.gc), len(self.ga)

    def _t(self, x) -> torch.Tensor:
        return torch.as_tensor(np.asarray(x, float), dtype=self.dtype)

    def as64(self) -> "Latent2":
        return self if self.dtype == torch.float64 else Latent2(self.gc, self.wc, self.ga, self.wa, self.kc.double(),
                                                                 self.ka.double(), torch.float64)

    # ---- the two halves of one step, shared by the forward pass, the stationary law and the backward pass

    def predict(self, f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """f (B, Gc, Ga), a density on the grid -> (Q (B, Gc, Ga), the predictive density of the next state; P (Gc, B, Ga),
        P[j, b, k] = sum_i wa_i f[b, j, i] Ka(a_k | c_j, a_i), kept for the E-step)."""
        B, Gc, Ga = f.shape
        kaw = self.ka.permute(1, 2, 0) * self._t(self.wa)[None, :, None]            # [j, i, k] = wa_i Ka(k | j, i)
        P = torch.bmm(f.permute(1, 0, 2), kaw)                                     # (Gc, B, Ga)
        kcw = self.kc * self._t(self.wc)[None, :]                                  # [c, j] = Kc(c | j) wc_j
        Q = (kcw @ P.reshape(Gc, B * Ga)).reshape(Gc, B, Ga).permute(1, 0, 2)
        return Q, P

    def pull(self, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """g (B, Gc, Ga) = wa_k phi(a_k) beta(c, a_k) at the next site -> (beta (B, Gc, Ga) at this site, M (Gc, B, Ga),
        M[j, b, k] = sum_c wc_c Kc(c | c_j) g[b, c, k], kept for the E-step)."""
        B, Gc, Ga = g.shape
        kcb = self.kc.T * self._t(self.wc)[None, :]                                # [j, c] = Kc(c | j) wc_c
        M = (kcb @ g.permute(1, 0, 2).reshape(Gc, B * Ga)).reshape(Gc, B, Ga)
        beta = torch.bmm(M, self.ka.permute(1, 0, 2)).permute(1, 0, 2)              # [j, b, i] -> (B, Gc, Ga)
        return beta, M

    def stationary(self, init: np.ndarray | None = None, iters: int = 20000, tol: float = 1e-12) -> np.ndarray:
        """mu[j, i], the fixed point of the transition operator (normalised with wc (x) wa), by power iteration (float64)."""
        K = self.as64()
        Gc, Ga = K.shape
        ww = K._t(K.wc)[:, None] * K._t(K.wa)[None, :]
        f = torch.ones((1, Gc, Ga), dtype=torch.float64) if init is None else K._t(init)[None]
        f = f / (f[0] * ww).sum()
        for _ in range(iters):
            g, _ = K.predict(f)
            g = g / (g[0] * ww).sum()
            done = float((g - f).abs().max()) < tol * float(g.max())
            f = g
            if done:
                break
        return f[0].numpy()


def _phi(ga: np.ndarray, X: np.ndarray, alpha: float, delta: float, dtype=DTYPE) -> torch.Tensor:
    """phi[b, t, k] = N(x_bt; alpha a_k, delta) up to a per-(b, t) factor (the max is removed for range)."""
    ll = -0.5 * (X[:, :, None] - alpha * ga[None, None, :]) ** 2 / delta
    return torch.as_tensor(np.exp(ll - ll.max(axis=2, keepdims=True)), dtype=dtype)


def _chunk(K: Latent2, X: np.ndarray, chunk) -> int | None:
    if chunk != "auto":
        return chunk
    Gc, Ga = K.shape
    return max(1, int(MEMORY_BYTES // (3 * X.shape[1] * Gc * Ga * 8)))


def _forward(K: Latent2, X, alpha, delta, log_mu):
    """normalised forward messages fw (L, B, Gc, Ga), the per-site rescalings n (L, B) and phi."""
    B, L = X.shape
    Gc, Ga = K.shape
    phi = _phi(K.ga, X, alpha, delta, K.dtype)
    ww = K._t(K.wc)[:, None] * K._t(K.wa)[None, :]
    mu = K._t(np.exp(log_mu - np.max(log_mu)))
    fw = torch.empty((L, B, Gc, Ga), dtype=K.dtype)
    n = torch.empty((L, B), dtype=torch.float64)
    f = mu[None] * phi[:, 0, None, :]
    for t in range(L):
        if t > 0:
            Q, _ = K.predict(f)
            f = Q * phi[:, t, None, :]
        s = (f * ww).sum(dim=(1, 2))
        f = f / s[:, None, None]
        fw[t], n[t] = f, s.double()
    return fw, n, phi, ww


def _lost(K: Latent2, n: torch.Tensor) -> np.ndarray:
    """the windows (B,) that the recursion in K's dtype cannot be trusted with; none in float64, where there is no better dtype."""
    if K.full is None:
        return np.zeros(n.shape[1], bool)
    return ~(n >= FLOAT32_LOW).all(dim=0).numpy()             # a NaN compares False


def latent2_window_logliks(K: Latent2, X, alpha, delta, log_mu) -> np.ndarray:
    """(B,) log-likelihood of every window, up to the X-only constant and the initial law's scale."""
    X = np.asarray(X, dtype=float)
    n = _forward(K, X, alpha, delta, log_mu)[1]
    with np.errstate(divide="ignore", invalid="ignore"):       # a lost window has log 0 here and is replaced below
        out = np.log(n.numpy()).sum(axis=0)
    lost = _lost(K, n)
    if lost.any():
        out[lost] = latent2_window_logliks(K.full, X[lost], alpha, delta, log_mu)
    return out


def latent2_bp_batch(K: Latent2, X, alpha, delta, log_mu, chunk="auto", return_c: bool = False):
    """Posterior means and variances of a_t (and, with return_c, the posterior means of c_t), each (B, L)."""
    X = np.asarray(X, dtype=float)
    ch = _chunk(K, X, chunk)
    if ch is not None and len(X) > ch:
        parts = [latent2_bp_batch(K, X[s:s + ch], alpha, delta, log_mu, chunk=None, return_c=return_c)
                 for s in range(0, len(X), ch)]
        return tuple(np.concatenate([p[i] for p in parts]) for i in range(len(parts[0])))
    B, L = X.shape
    fw, n, phi, ww = _forward(K, X, alpha, delta, log_mu)
    lost = _lost(K, n)
    ga, gc = torch.as_tensor(K.ga, dtype=torch.float64), torch.as_tensor(K.gc, dtype=torch.float64)
    means, vars_, cm = (np.empty((B, L)) for _ in range(3))
    beta = torch.ones_like(fw[0])
    for t in range(L - 1, -1, -1):
        post = (fw[t] * beta * ww).double()
        post = post / post.sum(dim=(1, 2), keepdim=True)
        pa = post.sum(dim=1)
        m = pa @ ga
        means[:, t] = m.numpy()
        vars_[:, t] = (pa @ ga ** 2 - m ** 2).numpy()
        cm[:, t] = (post.sum(dim=2) @ gc).numpy()
        if t == 0:
            break
        g = beta * phi[:, t, None, :] * K._t(K.wa)[None, None, :] / n[t].to(K.dtype)[:, None, None]
        beta, _ = K.pull(g)
    if K.full is not None:
        lost |= ~(np.isfinite(means) & np.isfinite(vars_) & np.isfinite(cm)).all(axis=1)
        if lost.any():
            means[lost], vars_[lost], cm[lost] = latent2_bp_batch(K.full, X[lost], alpha, delta, log_mu, return_c=True)
    return (means, vars_, cm) if return_c else (means, vars_)


def latent2_e_step(K: Latent2, X, alpha, delta, log_mu, chunk="auto"):
    """Expected transition masses of one E-step over a batch, and its log-likelihood (up to the X-only constant):

        xi_c[k, j]    = sum over chains and transitions of the posterior mass of (c_{t-1} = c_j, c_t = c_k)
        xi_a[k, j, i] = ... of (a_t = a_k, c_{t-1} = c_j, a_{t-1} = a_i)
        site1[j, i]   = ... of (c_1, a_1) = (c_j, a_i)

    Each transition carries unit mass, so xi_c.sum() = xi_a.sum() = B (L - 1). Returns (xi_c, xi_a, site1, loglik)."""
    X = np.asarray(X, dtype=float)
    ch = _chunk(K, X, chunk)
    if ch is not None and len(X) > ch:
        parts = [latent2_e_step(K, X[s:s + ch], alpha, delta, log_mu, chunk=None) for s in range(0, len(X), ch)]
        return tuple(sum(p[i] for p in parts) for i in range(4))
    B, L = X.shape
    Gc, Ga = K.shape
    fw, n, phi, ww = _forward(K, X, alpha, delta, log_mu)
    lost = _lost(K, n)
    if lost.any():                                            # the lost windows in float64, the others as they were
        parts = [latent2_e_step(K.full, X[lost], alpha, delta, log_mu, chunk=chunk)]
        if not lost.all():
            parts.append(latent2_e_step(K, X[~lost], alpha, delta, log_mu, chunk=None))
        return tuple(sum(p[i] for p in parts) for i in range(4))
    wa, wc = K._t(K.wa), K._t(K.wc)
    s_c = torch.zeros((Gc, Gc), dtype=torch.float64)         # [j, c]
    s_a = torch.zeros((Gc, Ga, Ga), dtype=torch.float64)     # [j, i, k]
    beta = torch.ones_like(fw[0])
    site1 = None
    for t in range(L - 1, -1, -1):
        if t == 0:
            post = (fw[0] * beta * ww).double()
            site1 = (post / post.sum(dim=(1, 2), keepdim=True)).sum(0)
            break
        g = beta * phi[:, t, None, :] * wa[None, None, :] / n[t].to(K.dtype)[:, None, None]   # (B, Gc, Ga) at site t
        _, P = K.predict(fw[t - 1])                                                       # (Gc, B, Ga)
        s_c += (P.reshape(Gc, B * Ga) @ g.permute(0, 2, 1).reshape(B * Ga, Gc)).double()
        beta_prev, M = K.pull(g)
        s_a += torch.bmm(fw[t - 1].permute(1, 2, 0), M).double()
        beta = beta_prev
    K64 = K.as64()
    wa, wc = K64._t(K.wa), K64._t(K.wc)
    xi_c = (s_c.T * K64.kc * wc[:, None] * wc[None, :]).numpy()                            # [k, j]
    xi_a = (s_a.permute(2, 0, 1) * K64.ka * wc[None, :, None] * wa[None, None, :]).numpy()  # [k, j, i]
    if K.full is not None and not (np.isfinite(xi_c).all() and np.isfinite(xi_a).all() and bool(torch.isfinite(site1).all())):
        return latent2_e_step(K.full, X, alpha, delta, log_mu)   # the backward pass overflowed: the whole batch in float64
    loglik = float(torch.log(n).sum()) + B * float(np.max(log_mu))       # the initial law's scale is the kernel's
    return xi_c, xi_a, site1.numpy(), loglik
