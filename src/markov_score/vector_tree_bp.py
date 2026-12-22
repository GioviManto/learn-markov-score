"""Exact grid BP for a chain whose state is a vector a_t in R^d, with a transition that factorises along the coordinates
(E103):

    K(a_t | a_{t-1}) = k_1(a_t^1 | a_{t-1}^1) prod_{c >= 2} k_c(a_t^c | a_{t-1}^{c-1}, a_t^{c-1}, a_{t-1}^c).

When the coordinates are coupled the posterior over (site, coordinate) has loops, so BP over the coordinates is not exact.
BP over the sites with the whole vector as the state is exact up to the grid. Its messages live on the product grid
(G^d values per chain), and the factorised transition is applied one coordinate at a time: d G^(d+2) operations per
site and chain instead of G^(2d) for a dense matrix.

Arrays. grid (G,), trapezoid weights w (G,). f1[x, y] = k_1(u_x | u_y), normalised over x with w (the package's
K[out, in]). fc[i, j, k, l] = k_c(u_l | a_{t-1}^{c-1} = u_i, a_t^{c-1} = u_j, a_{t-1}^c = u_k), normalised over l with w
(NeuralTripleEnergyKernel.log_k3's order). X (B, L, d): x_t^c = alpha a_t^c + sqrt(delta) z_t^c. mu (G,)*d: the law of
a_1 on the product grid, normalised with w^(x d). Messages are densities at the grid points; every sum over a coordinate
carries its trapezoid weight; each message is rescaled per chain at every site.
"""
from __future__ import annotations

import numpy as np
import torch

_X, _Y = "ABCD", "abcd"
MEMORY_BYTES = 1.0e9


def _wd(w: torch.Tensor, d: int) -> torch.Tensor:
    out = w
    for _ in range(d - 1):
        out = out[..., None] * w
    return out


class FactorisedKernel:
    """The transition operator of K above on the product grid, and its transpose."""

    def __init__(self, grid, weights, log_f1, log_fc=()):
        self.grid = torch.as_tensor(np.asarray(grid, dtype=float))
        self.w = torch.as_tensor(np.asarray(weights, dtype=float))
        self.d = 1 + len(log_fc)
        if self.d > 4:
            raise ValueError("FactorisedKernel supports d <= 4")
        f1 = torch.exp(torch.as_tensor(np.asarray(log_f1, dtype=float)))
        fc = [torch.exp(torch.as_tensor(np.asarray(f, dtype=float))) for f in log_fc]
        self.f1 = f1
        # h2[y1, x1, y2, x2] = k_1(x1 | y1) k_2(x2 | y1, x1, y2): the first two factors, which both carry y1
        self.fac = [f1.T[:, :, None, None] * fc[0]] + fc[1:] if fc else []
        self.wd = _wd(self.w, self.d)

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        """m'(x) = sum_y K(x | y) w(y) m(y) for m of shape (B,) + (G,)*d."""
        cur = m * self.wd
        if self.d == 1:
            return torch.einsum("Aa,za->zA", self.f1, cur)
        sub = "z" + _Y[:self.d]
        for c in range(2, self.d + 1):
            fsub = _Y[c - 2] + _X[c - 2] + _Y[c - 1] + _X[c - 1]
            out = "z" + _X[:c] + (_Y[c - 1:self.d] if c < self.d else "")
            cur = torch.einsum(f"{fsub},{sub}->{out}", self.fac[c - 2], cur)
            sub = out
        return cur

    def backward(self, n: torch.Tensor) -> torch.Tensor:
        """n'(y) = sum_x K(x | y) w(x) n(x): the transpose, eliminating x_d first."""
        cur = n * self.wd
        if self.d == 1:
            return torch.einsum("Aa,zA->za", self.f1, cur)
        sub = "z" + _X[:self.d]
        for c in range(self.d, 1, -1):
            fsub = _Y[c - 2] + _X[c - 2] + _Y[c - 1] + _X[c - 1]
            out = "z" + (_X[:c - 1] + _Y[c - 2:self.d] if c > 2 else _Y[:self.d])
            cur = torch.einsum(f"{fsub},{sub}->{out}", self.fac[c - 2], cur)
            sub = out
        return cur

    def stationary(self, iters: int = 20000, tol: float = 1e-12) -> torch.Tensor:
        """The fixed point of the forward operator (the discretised chain's stationary law), by power iteration."""
        G, d = len(self.w), self.d
        f = torch.ones((1,) + (G,) * d, dtype=torch.float64)
        f = f / (f * self.wd).sum()
        for _ in range(iters):
            g = self.forward(f)
            g = g / (g * self.wd).sum()
            done = float((g - f).abs().max()) < tol * float(g.max())
            f = g
            if done:
                break
        return f[0]


def _phi(grid: torch.Tensor, X: torch.Tensor, alpha: float, delta: float) -> torch.Tensor:
    """phi[b, t, c, g] = N(x_t^c; alpha u_g, delta) up to a per-(b, t, c) constant (max-rescaled)."""
    lp = -0.5 * (X[..., None] - alpha * grid) ** 2 / delta
    return torch.exp(lp - lp.max(dim=-1, keepdim=True).values)


def _outer(phi_t: torch.Tensor) -> torch.Tensor:
    """(B, d, G) -> (B,) + (G,)*d, the product of the coordinates' likelihoods."""
    B, d, G = phi_t.shape
    out = phi_t[:, 0]
    for c in range(1, d):
        out = out[..., None] * phi_t[:, c].reshape((B,) + (1,) * c + (G,))
    return out


def _norm(f: torch.Tensor, d: int) -> torch.Tensor:
    return f / f.sum(dim=tuple(range(1, d + 1)), keepdim=True)


def vector_bp_batch(kernel: FactorisedKernel, X, alpha: float, delta: float, mu=None, chunk="auto") -> np.ndarray:
    """Posterior means E[a_t^c | x], shape (B, L, d), for noisy chains X (B, L, d)."""
    X = np.asarray(X, dtype=float)
    B, L, d = X.shape
    if d != kernel.d:
        raise ValueError(f"X has {d} coordinates, the kernel {kernel.d}")
    G = len(kernel.w)
    if chunk == "auto":
        chunk = max(1, int(MEMORY_BYTES // ((L + 2 * G) * G ** d * 8)))
    mu = kernel.stationary() if mu is None else mu
    if chunk is not None and B > chunk:
        return np.concatenate([vector_bp_batch(kernel, X[s:s + chunk], alpha, delta, mu, chunk=None)
                               for s in range(0, B, chunk)])
    Xt = torch.as_tensor(X)
    phi = _phi(kernel.grid, Xt, alpha, delta)                                  # (B, L, d, G)
    fw = []
    f = _norm(mu[None].expand((B,) + mu.shape).clone(), d)
    for t in range(L):
        fw.append(f)
        if t < L - 1:
            f = _norm(kernel.forward(_norm(f * _outer(phi[:, t]), d)), d)
    means = np.empty((B, L, d))
    bk = torch.ones((B,) + (G,) * d, dtype=torch.float64)
    axes = tuple(range(1, d + 1))
    for t in range(L - 1, -1, -1):
        post = fw[t] * _outer(phi[:, t]) * bk * kernel.wd
        post = post / post.sum(dim=axes, keepdim=True)
        for c in range(d):
            other = tuple(a for a in axes if a != c + 1)
            marg = post.sum(dim=other) if other else post                           # (B, G)
            means[:, t, c] = (marg @ kernel.grid).numpy()
        if t > 0:
            bk = _norm(kernel.backward(_norm(_outer(phi[:, t]) * bk, d)), d)
    return means


def scalar_factor_bp(grid, weights, log_k, X, alpha, delta, log_mu=None):
    """The product arm: scalar grid BP per coordinate with that coordinate's kernel, coordinates independent.
    log_k: one (G, G) K[out, in] per coordinate; X (B, L, d). The initial law of each coordinate is its kernel's
    stationary law unless log_mu gives one per coordinate."""
    from markov_score.bp_grid import grid_bp_batch
    from markov_score.kernel_readings import stationary_law

    X = np.asarray(X, dtype=float)
    out = np.empty_like(X)
    for c in range(X.shape[2]):
        lm = np.log(np.maximum(stationary_law(log_k[c], np.asarray(weights)), 1e-300)) if log_mu is None else log_mu[c]
        out[:, :, c] = grid_bp_batch(grid, weights, log_k[c], X[:, :, c], alpha, delta, lm)[0]
    return out
