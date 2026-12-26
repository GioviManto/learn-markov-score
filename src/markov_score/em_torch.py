"""EM's expensive pieces in torch, for a GPU: the E-step, the batch BP of the scoring and the MDN kernel's M-steps (E152).

The recursion is `em._e_step_chunk`'s and `bp_grid.grid_bp_batch`'s, line for line, in double precision; the noise level is
a number per sequence, so that all levels go through in one pass. `tests/test_em_torch.py` holds each function against the
original on the CPU. `use(device)` puts them in place of `em.e_step_multi` for `em.fit_em`, whose loop is not touched.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
import torch
import torch.nn as nn

from markov_score import em
from markov_score.em import ExpectedStatistics
from markov_score.energy_kernel import NeuralEnergyKernel
from markov_score.tilted_kernel import _quad_weights

ROW_SITES = 2 ** 16                  # sites processed at once: 2048 sequences of 32
LOG_2PI = math.log(2.0 * math.pi)


def _t(x, device):
    return torch.tensor(np.asarray(x, dtype=float), dtype=torch.float64, device=device)


def _guard(v: torch.Tensor, message: str) -> None:
    if not bool((torch.isfinite(v) & (v > 0)).all()):
        raise FloatingPointError(message)


def _messages(g, w, K, X, al, de, log_mu):
    """Forward and backward messages, the row-shifted likelihood table and the forward log-masses."""
    B, L = X.shape
    ell = -0.5 * (X[:, :, None] - al[:, None, None] * g) ** 2 / de[:, None, None]
    shift = ell.amax(2)
    ell = torch.exp(ell - shift[:, :, None])
    fwd = torch.empty((L, B, len(g)), dtype=torch.float64, device=g.device)
    bwd = torch.empty_like(fwd)
    fwd[0] = torch.exp(log_mu)
    log_z, masses = torch.zeros(B, dtype=torch.float64, device=g.device), []
    for i in range(L - 1):
        out = (fwd[i] * ell[:, i] * w) @ K.T
        mass = out @ w
        masses.append(mass)
        fwd[i + 1] = out / mass[:, None]
        log_z = log_z + torch.log(mass)
    bwd[-1] = 1.0
    for i in range(L - 1, 0, -1):
        out = (bwd[i] * ell[:, i] * w) @ K
        mass = out @ w
        masses.append(mass)
        bwd[i - 1] = out / mass[:, None]
    _guard(torch.stack(masses), "A message lost all mass.")
    return fwd, bwd, ell, shift, log_z


def e_step(grid, weights, log_K, X, alpha, delta, log_mu=None, device="cpu", rows=None) -> ExpectedStatistics:
    """`em.e_step` with one noise level per sequence (alpha, delta: (B,) or numbers)."""
    X = np.atleast_2d(np.asarray(X, float))
    B, L = X.shape
    g, w, K = _t(grid, device), _t(weights, device), torch.exp(_t(log_K, device))
    mu = -0.5 * g ** 2 - 0.5 * LOG_2PI if log_mu is None else _t(log_mu, device)
    al_all, de_all = (np.broadcast_to(np.asarray(v, float), (B,)) for v in (alpha, delta))
    rows = rows or max(1, ROW_SITES // L)
    C, site1, log_ev = 0.0, 0.0, 0.0
    for s in range(0, B, rows):
        x, al, de = _t(X[s:s + rows], device), _t(al_all[s:s + rows], device), _t(de_all[s:s + rows], device)
        fwd, bwd, ell, shift, log_z = _messages(g, w, K, x, al, de, mu)
        lt = ell.transpose(0, 1) * w
        F, G = (fwd * lt)[:-1].reshape(-1, len(g)), (bwd * lt)[1:].reshape(-1, len(g))
        part = (G * (F @ K.T)).sum(1)
        _guard(part, "Pairwise belief lost all mass.")
        C = C + (G / part[:, None]).T @ F
        raw1 = fwd[0] * ell[:, 0] * bwd[0]
        site1 = site1 + ((raw1 / (raw1 @ w)[:, None]) * w).sum(0)
        tail = (fwd[-1] * ell[:, -1]) @ w
        log_ev = log_ev + (log_z + torch.log(tail) + shift.sum(1) - 0.5 * L * torch.log(2.0 * math.pi * de)).sum()
    return ExpectedStatistics(xi=(C * K).cpu().numpy(), site1=site1.cpu().numpy(), log_evidence=float(log_ev),
                              n_edges=B * (L - 1), n_chains=B)


def e_step_multi(grid, weights, log_K, groups, log_mu=None, chunk=None, device="cpu") -> ExpectedStatistics:
    """`em.e_step_multi`: the groups of all noise levels in one pass."""
    groups = list(groups)
    n = [len(np.atleast_2d(X)) for X, _, _ in groups]
    return e_step(grid, weights, log_K, np.concatenate([np.atleast_2d(X) for X, _, _ in groups]),
                  np.repeat([float(a) for _, a, _ in groups], n), np.repeat([float(d) for _, _, d in groups], n), log_mu, device)


def posterior_mean(grid, weights, log_K, X, alpha, delta, log_mu=None, device="cpu", rows=None) -> np.ndarray:
    """The means of `bp_grid.grid_bp_batch` (which divides by the same masses)."""
    X = np.atleast_2d(np.asarray(X, float))
    g, w, K = _t(grid, device), _t(weights, device), torch.exp(_t(log_K, device))
    mu = -0.5 * g ** 2 - 0.5 * LOG_2PI if log_mu is None else _t(log_mu, device)
    out, rows = [], rows or max(1, ROW_SITES // X.shape[1])
    for s in range(0, len(X), rows):
        x = _t(X[s:s + rows], device)
        one = torch.ones(len(x), dtype=torch.float64, device=device)
        fwd, bwd, ell, _, _ = _messages(g, w, K, x, one * float(alpha), one * float(delta), mu)
        raw = fwd * ell.transpose(0, 1) * bwd
        mass = raw @ w
        _guard(mass, "A belief lost all mass.")
        out.append(((raw @ (g * w)) / mass).T.cpu().numpy())
    return np.concatenate(out)


_ORIGINAL = em.e_step_multi


def use(device: str | None) -> None:
    """`em.fit_em` takes its E-step from here on `device`; None puts the original back."""
    em.e_step_multi = _ORIGINAL if device is None else \
        (lambda grid, w, log_K, groups, log_mu=None, chunk=None: e_step_multi(grid, w, log_K, groups, log_mu, chunk, device))


# ---------------------------------------------------------------------------------------------- the MDN kernel

def _net(hidden: int, C: int) -> nn.Module:
    return nn.Sequential(nn.Linear(1, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 3 * C)).double()


def _state(kernel) -> dict:
    """The parameters of a `kernels.MDNKernel` as the state of `_net` (its weights are stored transposed)."""
    p = [torch.as_tensor(np.asarray(x, float).copy()) for x in kernel.net.params]
    return {f"{2 * k}.{name}": (p[2 * k + j].T.contiguous() if j == 0 else p[2 * k + j])
            for k in range(3) for j, name in ((0, "weight"), (1, "bias"))}


def _log_k(net, C: int, grid, device) -> torch.Tensor:
    """`MDNKernel.log_transition_matrix`: a mixture of C Gaussians per column, normalised on the grid."""
    g = _t(grid, device)
    out = net(g[:, None])
    log_pi = out[:, :C] - torch.logsumexp(out[:, :C], 1, keepdim=True)
    m, ls2 = out[:, C:2 * C], out[:, 2 * C:]
    ls2 = ls2 + (ls2.clamp(-12.0, 6.0) - ls2).detach()             # the original clips the value and not the gradient
    comp = log_pi[None] - 0.5 * (LOG_2PI + ls2[None]) - 0.5 * (g[:, None, None] - m[None]) ** 2 * torch.exp(-ls2)[None]
    lk = torch.logsumexp(comp, 2)
    return lk - torch.logsumexp(lk + torch.log(_t(_quad_weights(grid), device))[:, None], 0, keepdim=True)


@dataclass(frozen=True)
class MDNShared(NeuralEnergyKernel):
    """The MDN kernel learned with the neural kernel's M-step: ten Adam steps, halved and restarted when Q does not rise."""
    C: int = 4

    @classmethod
    def start(cls, kernel, lr=1e-2, n_inner=10, device="cpu"):
        return cls(state=_state(kernel), hidden=kernel.net.sizes[1], half_width=1.0, lr=lr, lr_max=lr, n_inner=n_inner,
                   device=device, fresh_on_reject=True, C=kernel.n_components)

    def _net(self):
        net = _net(self.hidden, self.C).to(self.device)
        net.load_state_dict(self.state)
        return net

    def _log_k(self, net, grid):
        return _log_k(net, self.C, grid, self.device)

    @property
    def theta(self):                                   # in MDNKernel's order and layout
        return np.concatenate([(v.T if v.ndim == 2 else v).numpy().ravel() for v in self.state.values()])


@dataclass(frozen=True)
class MDNOwn:
    """`kernels.MDNKernel` with its own M-step: one Adam direction, five step sizes, half the rate if none raises Q."""
    state: dict
    hidden: int
    C: int
    lr: float = 5e-2
    scales: tuple = (1.0, 0.5, 0.25, 0.125, 0.0625)
    device: str = "cpu"
    adam: tuple | None = field(default=None, repr=False)

    @classmethod
    def start(cls, kernel, device="cpu"):
        return cls(state=_state(kernel), hidden=kernel.net.sizes[1], C=kernel.n_components, lr=kernel.lr, device=device)

    theta = MDNShared.theta

    def _module(self, state=None):
        net = _net(self.hidden, self.C).to(self.device)
        net.load_state_dict(self.state if state is None else state)
        return net

    def log_transition_matrix(self, grid):
        with torch.no_grad():
            return _log_k(self._module(), self.C, grid, self.device).cpu().numpy()

    def m_step(self, stats, grid) -> "MDNOwn":
        xi, net = _t(stats.xi, self.device), self._module()
        q = (xi * _log_k(net, self.C, grid, self.device)).sum()
        names, params = zip(*net.named_parameters())
        grads = torch.autograd.grad(-q / max(stats.n_edges, 1), params)
        m, v, step = self.adam or ([torch.zeros_like(p) for p in params], [torch.zeros_like(p) for p in params], 0)
        step += 1
        m = [0.9 * a + 0.1 * g for a, g in zip(m, grads)]
        v = [0.999 * a + 0.001 * g ** 2 for a, g in zip(v, grads)]
        move = [self.lr * (a / (1 - 0.9 ** step)) / (torch.sqrt(b / (1 - 0.999 ** step)) + 1e-8) for a, b in zip(m, v)]
        for s in self.scales:
            state = {k: (p - s * d).detach() for k, p, d in zip(names, params, move)}
            with torch.no_grad():
                q1 = (xi * _log_k(self._module(state), self.C, grid, self.device)).sum()
            if bool(torch.isfinite(q1)) and bool(q1 >= q):
                return replace(self, state={k: x.cpu() for k, x in state.items()}, adam=(m, v, step))
        return replace(self, lr=self.lr * 0.5, adam=(m, v, step))
