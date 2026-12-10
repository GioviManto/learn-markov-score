"""A neural energy kernel that also takes the link's position: one network for a chain whose kernel changes (E68).

    K_theta,k(a' | a) = exp(-E_theta(a, a', s_k)) / Z_theta,k(a),      s_k = 2 k / (L - 2) - 1 in [-1, 1],

for the link from site k to site k + 1 (k = 0 .. L - 2), normalised over a' with the trapezoid weights of the grid,
(E111: `pos = "fourier"` replaces s_k by the 2 n_freq features sin, cos(2 pi m k / 64), m = 1 .. n_freq, so a periodic
dependence on the site continues past the training length; `log_transition_matrices(grid, n_links, extend)` evaluates
the kernel at another number of links: the relative position stretched over them, or continued as 2 k / (L_train - 2) - 1),
separately for every (k, a). It is `energy_kernel.NeuralEnergyKernel` with a third input. The site enters smoothly, so
neighbouring links share what they learn; the network can still make the kernel change quickly where the data demand it.
The last layer starts at zero, so the first kernel is uniform at every link. Inputs (a, a') are scaled by 2 / half_width
as in NeuralEnergyKernel; float64 throughout.

M-step: the generalised M-step of NeuralEnergyKernel, with `fresh_on_reject` (the E60 rule): `n_inner` Adam steps on
Q(theta) = sum_k sum_ij xi_k[i, j] log K_theta,k[i, j] / n_edges, redone at half the rate if Q did not increase (up to
`max_halvings` times), the rate growing back by 25% after a first-attempt success. Q never decreases. `stats` needs
`xi` of shape (L - 1, N_g, N_g) (per-link statistics, `site_bp.site_bp_batch(pairs=True).xi`) and `n_edges`.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn as nn

from markov_score.tilted_kernel import _quad_weights


FOURIER_BASE = 64.0


def _mlp(hidden: int, n_in: int = 3) -> nn.Module:
    return nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                         nn.Linear(hidden, 1)).double()


def position_features(pos: str, n_links: int, n_freq: int = 8, n_train: int | None = None,
                      extend: str = "stretch") -> np.ndarray:
    """(n_links, F) position features of the links. "rel": s_k in [-1, 1] over the links ("stretch"), or on the
    training scale 2 k / (n_train - 1) - 1 continued past 1 ("continue"); "fourier": sin, cos(2 pi m k / 64)."""
    if pos == "rel":
        if extend == "stretch" or n_train is None or n_links == n_train:
            return link_positions(n_links)[:, None]
        if extend != "continue":
            raise ValueError(extend)
        return (2.0 * np.arange(n_links) / max(n_train - 1, 1) - 1.0)[:, None]
    if pos == "fourier":
        ang = 2.0 * np.pi * np.arange(n_links)[:, None] * np.arange(1, n_freq + 1)[None, :] / FOURIER_BASE
        return np.concatenate([np.sin(ang), np.cos(ang)], axis=1)
    raise ValueError(f"unknown position encoding {pos!r}")


def link_positions(n_links: int) -> np.ndarray:
    return np.linspace(-1.0, 1.0, n_links) if n_links > 1 else np.zeros(1)


@dataclass(frozen=True)
class SiteEnergyKernel:
    state: dict
    hidden: int
    half_width: float
    n_links: int
    lr: float = 1e-2
    lr_max: float = 1e-2
    n_inner: int = 10
    max_halvings: int = 6
    opt_state: dict | None = None
    pos: str = "rel"
    n_freq: int = 8

    @classmethod
    def init(cls, hidden: int, seed: int, half_width: float, n_links: int, lr: float = 1e-2,
             n_inner: int = 10, pos: str = "rel", n_freq: int = 8) -> SiteEnergyKernel:
        n_in = 2 + position_features(pos, 1, n_freq).shape[1]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = _mlp(hidden, n_in)
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
        return cls(state={k: v.detach().clone() for k, v in net.state_dict().items()}, hidden=hidden,
                   half_width=float(half_width), n_links=int(n_links), lr=lr, lr_max=lr, n_inner=n_inner, pos=pos,
                   n_freq=int(n_freq))

    @property
    def name(self) -> str:
        return f"site_energy_H{self.hidden}" + ("" if self.pos == "rel" else f"_{self.pos}")

    @property
    def n_in(self) -> int:
        return 2 + position_features(self.pos, 1, self.n_freq).shape[1]

    @property
    def theta(self) -> np.ndarray:
        return np.concatenate([v.numpy().ravel() for v in self.state.values()])

    def _net(self) -> nn.Module:
        net = _mlp(self.hidden, self.n_in)
        net.load_state_dict(self.state)
        return net

    def _log_k(self, net: nn.Module, grid: np.ndarray, feats: np.ndarray | None = None) -> torch.Tensor:
        """(L - 1, N_g, N_g) log K_k[i, j] = log K_k(u_i | u_j), each column of each link a density on the grid."""
        u = torch.as_tensor(grid, dtype=torch.float64) * (2.0 / self.half_width)
        n = len(grid)
        log_w = torch.log(torch.as_tensor(_quad_weights(grid), dtype=torch.float64))
        if self.pos == "rel" and feats is None:                                  # E68's path, unchanged
            s = torch.as_tensor(link_positions(self.n_links), dtype=torch.float64)
            m = self.n_links
            pairs = torch.stack([u[None, None, :].expand(m, n, n), u[None, :, None].expand(m, n, n),
                                 s[:, None, None].expand(m, n, n)], dim=-1)             # [k, i, j] = (u_j, u_i, s_k)
            logits = -net(pairs.reshape(-1, 3)).reshape(m, n, n)
            return logits - torch.logsumexp(logits + log_w[None, :, None], dim=1, keepdim=True)
        if feats is None:
            feats = position_features(self.pos, self.n_links, self.n_freq)
        f = torch.as_tensor(feats, dtype=torch.float64)
        m = f.shape[0]
        W, b = net[0].weight, net[0].bias                                        # first layer by broadcasting
        h = (u[None, None, :, None] * W[:, 0] + u[None, :, None, None] * W[:, 1]
             + (f @ W[:, 2:].T)[:, None, None, :] + b)                           # (m, n, n, hidden)
        logits = -net[1:](h).squeeze(-1)
        return logits - torch.logsumexp(logits + log_w[None, :, None], dim=1, keepdim=True)

    def log_transition_matrices(self, grid: np.ndarray, n_links: int | None = None, extend: str = "stretch",
                                chunk: int = 16) -> np.ndarray:
        """Log kernels of the training links, or of `n_links` links (E111) with the position stretched or continued
        (see `position_features`); evaluated in chunks of links (each link is normalised on its own)."""
        with torch.no_grad():
            net = self._net()
            if n_links is None or (n_links == self.n_links and self.pos == "rel"):
                if self.pos == "rel":
                    return self._log_k(net, grid).numpy()
                n_links = self.n_links
            F = position_features(self.pos, int(n_links), self.n_freq, n_train=self.n_links, extend=extend)
            return np.concatenate([self._log_k(net, grid, F[s:s + chunk]).numpy() for s in range(0, len(F), chunk)])

    def m_step(self, stats, grid: np.ndarray) -> SiteEnergyKernel:
        xi = torch.as_tensor(np.asarray(stats.xi), dtype=torch.float64)
        if xi.shape[0] != self.n_links:
            raise ValueError(f"per-link statistics expected: xi has {xi.shape[0]} links, the kernel {self.n_links}")
        scale = 1.0 / max(int(stats.n_edges), 1)
        net = self._net()

        def q() -> torch.Tensor:
            return (xi * self._log_k(net, grid)).sum() * scale

        with torch.no_grad():
            q0 = float(q())
        lr = self.lr
        for attempt in range(self.max_halvings + 1):
            net.load_state_dict(self.state)
            opt = torch.optim.Adam(net.parameters(), lr=lr)
            if self.opt_state is not None and attempt == 0:
                opt.load_state_dict(copy.deepcopy(self.opt_state))
                for g in opt.param_groups:
                    g["lr"] = lr
            for _ in range(self.n_inner):
                opt.zero_grad(set_to_none=True)
                (-q()).backward()
                opt.step()
            with torch.no_grad():
                q1 = float(q())
            if np.isfinite(q1) and q1 >= q0:
                new_lr = min(lr * 1.25, self.lr_max) if attempt == 0 else lr
                return replace(self, state={k: v.detach().clone() for k, v in net.state_dict().items()},
                               lr=new_lr, opt_state=copy.deepcopy(opt.state_dict()))
            lr *= 0.5
        return replace(self, lr=lr, opt_state=None)
