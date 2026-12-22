"""E101's two-dimensional latent kernel, "c drives a", and its EM through 2-D grid BP (markov_score.latent2_bp).

    c_t = Kc(. | c_{t-1})                                  any first-order kernel of the library (the mixture or the energy kernel)
    a_t = d a_{t-1} + (1 - d) c_{t-1} + sqrt(s2) z_t        z_t ~ N(0, 1)

The latent c has no scale of its own: the gain of c into a is fixed to 1 - d (unit gain at rest, a = c when both settle), which
pins c's scale and location to a's without loss of generality (rescaling c changes nothing a can see). d is kept in [-0.99, 0.99]
and s2 is floored at a quarter of the a-grid spacing squared.

M-step (generalised, one block each): Kc by its own M-step on the expected c-pair masses xi_c (kernel.m_step); (d, s2) by
weighted least squares on the expected (a_t, c_{t-1}, a_{t-1}) masses xi_a, with the residual (a' - c) - d (a - c).

fit_latent2_em runs EM through 2-D grid BP with the kernel's own stationary law as the initial law (E33's rule). Because that law
moves with the kernel and lies outside the M-step, a proposal is ACCEPTED only if it does not lower the log-likelihood of the data
(scored by the proposal's own E-step, so an accepted step costs nothing extra); otherwise the Kc-only and the (d, s2)-only proposals are tried, and for a kernel with a learning rate the Kc
step is retried at half the rate (up to three times); if none raises it, EM has stalled and stops (the last kernel is saved at the
remaining checkpoints). The log-likelihood is therefore monotone by construction; the trace and the rejections are returned.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np
import torch

from markov_score.em import ExpectedStatistics
from markov_score.latent2_bp import Latent2, _forward, latent2_e_step, normalise_ka, normalise_kc

D_LIM = 0.99


@dataclass(frozen=True)
class Latent2Kernel:
    kc: object              # a first-order kernel: log_transition_matrix(grid)[k, j], m_step(ExpectedStatistics, grid)
    d: float
    s2: float

    @property
    def name(self) -> str:
        return f"latent2_{getattr(self.kc, 'name', type(self.kc).__name__)}"

    @property
    def theta(self) -> np.ndarray:
        return np.concatenate([[self.d, self.s2], np.asarray(self.kc.theta, float)])

    def log_kc(self, gc, wc) -> np.ndarray:
        return normalise_kc(np.asarray(self.kc.log_transition_matrix(gc), float), wc)

    def log_ka(self, gc, ga, wa) -> np.ndarray:
        mean = self.d * ga[None, None, :] + (1.0 - self.d) * gc[None, :, None]
        return normalise_ka(-0.5 * (ga[:, None, None] - mean) ** 2 / self.s2, wa)

    def grid_kernel(self, gc, wc, ga, wa, dtype=torch.float64) -> Latent2:
        return Latent2.from_logs(gc, wc, ga, wa, self.log_kc(gc, wc), self.log_ka(gc, ga, wa), dtype=dtype)

    def m_step_kc(self, xi_c, n_edges, gc) -> "Latent2Kernel":
        st = ExpectedStatistics(xi=xi_c, site1=xi_c.sum(axis=0) * 0.0, log_evidence=0.0, n_edges=int(n_edges), n_chains=1)
        return replace(self, kc=self.kc.m_step(st, gc))

    def m_step_ka(self, xi_a, gc, ga) -> "Latent2Kernel":
        """(d, s2) by weighted least squares on xi_a[k, j, i] = mass of (a_t = ga_k, c_{t-1} = gc_j, a_{t-1} = ga_i)."""
        y = ga[:, None, None] - gc[None, :, None]                        # a' - c
        x = ga[None, None, :] - gc[None, :, None]                        # a - c
        sxx, sxy = float((xi_a * x * x).sum()), float((xi_a * x * y).sum())
        d = float(np.clip(sxy / sxx, -D_LIM, D_LIM)) if sxx > 0 else self.d
        r = y - d * x
        floor = 0.25 * float(ga[1] - ga[0]) ** 2
        s2 = max(float((xi_a * r * r).sum() / max(xi_a.sum(), 1e-300)), floor)
        return replace(self, d=d, s2=s2)


def latent2_loglik(K: Latent2, groups, log_mu) -> float:
    """sum over groups of the log-likelihood (up to the X-only constant), one forward pass each."""
    tot = 0.0
    for X, al, de in groups:
        X = np.asarray(X, float)
        step = max(1, int(512e6 // (3 * X.shape[1] * K.shape[0] * K.shape[1] * 8)))
        for s in range(0, len(X), step):
            _, n, _, _ = _forward(K, X[s:s + step], al, de, log_mu)
            tot += float(np.log(n.numpy()).sum()) + len(X[s:s + step]) * float(np.max(log_mu))
    return tot


@dataclass
class _State:
    kernel: Latent2Kernel
    mu: np.ndarray
    ll: float
    xi_c: np.ndarray
    xi_a: np.ndarray
    n_edges: int


def _e_step(kernel, grids, groups, mu_init, dtype) -> _State:
    """The kernel's stationary law, then one E-step over every group: masses, edges and the log-likelihood."""
    gc, wc, ga, wa = grids
    K = kernel.grid_kernel(gc, wc, ga, wa, dtype)
    mu = K.stationary(init=mu_init)
    log_mu = np.log(np.maximum(mu, 1e-300))
    xi_c, xi_a = np.zeros((len(gc), len(gc))), np.zeros((len(ga), len(gc), len(ga)))
    ll, n_edges = 0.0, 0
    for X, al, de in groups:
        xc, xa, _, l = latent2_e_step(K, X, al, de, log_mu)
        xi_c += xc
        xi_a += xa
        ll += l
        n_edges += int(np.asarray(X).shape[0] * (np.asarray(X).shape[1] - 1))
    return _State(kernel, mu, ll, xi_c, xi_a, n_edges)


def _finite(kernel) -> bool:
    return bool(np.all(np.isfinite(kernel.theta)))


def _proposals(cur: _State, gc, ga):
    """both blocks, then Kc alone, then (d, s2) alone, then (a kernel with a rate) Kc at 1/2, 1/4, 1/8 of its rate."""
    k = cur.kernel
    kc_new = k.m_step_kc(cur.xi_c, cur.n_edges, gc)
    yield kc_new.m_step_ka(cur.xi_a, gc, ga)
    yield kc_new
    yield k.m_step_ka(cur.xi_a, gc, ga)
    if hasattr(k.kc, "lr"):
        for h in (0.5, 0.25, 0.125):
            yield replace(k, kc=replace(k.kc, lr=k.kc.lr * h)).m_step_kc(cur.xi_c, cur.n_edges, gc)


def fit_latent2_em(kernel: Latent2Kernel, grids, groups, ladder, dtype=torch.float64, log=None):
    """EM through 2-D grid BP; grids = (gc, wc, ga, wa); groups = [(X, alpha, delta), ...]. Each proposal is scored by its
    own E-step (the log-likelihood comes with it), so an accepted step costs one E-step. Returns ({iteration: kernel}, info)
    with info = {sec_per_iter, ll_trace (per iteration, per site), rejected, partial, stalled_at}."""
    gc, wc, ga, wa = grids
    ladder = set(int(i) for i in ladder)
    top = max(ladder)
    n_sites = sum(np.asarray(X).size for X, _, _ in groups)
    t0 = time.perf_counter()
    cur = _e_step(kernel, grids, groups, None, dtype)
    saved, trace, rejected, partial, stalled = {}, [cur.ll / n_sites], 0, 0, -1
    for it in range(top + 1):
        if it in ladder:
            saved[it] = cur.kernel
        if it == top:
            break
        if stalled < 0:
            new = None
            for i, prop in enumerate(_proposals(cur, gc, ga)):
                if not _finite(prop):
                    rejected += 1
                    continue
                st = _e_step(prop, grids, groups, cur.mu, dtype)
                if np.isfinite(st.ll) and st.ll >= cur.ll:
                    new, partial = st, partial + int(i > 0)
                    break
                rejected += 1
            if new is None:
                stalled = it
                if log is not None:
                    log(f"    it {it}: no proposal raises the log-likelihood; EM stops")
            else:
                cur = new
        trace.append(cur.ll / n_sites)
        if log is not None and it % 20 == 0:
            log(f"    it {it}: ll/site {cur.ll / n_sites:.6f} d {cur.kernel.d:.4f} s2 {cur.kernel.s2:.4f}")
    info = {"sec_per_iter": (time.perf_counter() - t0) / max(top, 1), "ll_trace": trace, "rejected": rejected,
            "partial": partial, "stalled_at": stalled}
    return saved, info
