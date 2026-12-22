"""The neural three-lag kernel (E107 part B): E105's NeuralPairEnergyKernel with one more lag.

    K3_theta(a_t | a_{t-1}, a_{t-2}, a_{t-3}) = exp(-E_theta(a_{t-3}, a_{t-2}, a_{t-1}, a_t)) / Z_theta(a_{t-3}, a_{t-2}, a_{t-1}),

E_theta a small MLP from the quadruple to one number, normalised over a_t by the trapezoid sum the three-lag BP uses
(markov_score.triple_bp; arrays in natural order, log_k3[i, j, k, l] with l = a_t). The M-step is the pair kernel's:
`n_inner` Adam steps on Q, the step redone at half the rate if Q did not rise, the rate grows 25% after a first-attempt
success, fresh Adam state after a rejection. The last layer starts at zero (a uniform kernel). Float64 throughout.
`m_step` returns a NEW kernel and never mutates the receiver.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn as nn

from markov_score.energy_kernel import _cpu


def _mlp(hidden: int) -> nn.Module:
    return nn.Sequential(nn.Linear(4, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                         nn.Linear(hidden, 1)).double()


@dataclass(frozen=True)
class NeuralTripleEnergyKernel:
    state: dict
    hidden: int
    half_width: float
    lr: float = 1e-2
    lr_max: float = 1e-2
    n_inner: int = 10
    max_halvings: int = 6
    opt_state: dict | None = None
    accepted: bool = True

    @classmethod
    def init(cls, hidden: int, seed: int, half_width: float, lr: float = 1e-2, n_inner: int = 10):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = _mlp(hidden)
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
        return cls(state={k: v.detach().clone() for k, v in net.state_dict().items()}, hidden=hidden,
                   half_width=float(half_width), lr=lr, lr_max=lr, n_inner=n_inner)

    @property
    def name(self) -> str:
        return f"triple_energy_net_H{self.hidden}"

    @property
    def theta(self) -> np.ndarray:
        return np.concatenate([v.numpy().ravel() for v in self.state.values()])

    def _net(self) -> nn.Module:
        net = _mlp(self.hidden)
        net.load_state_dict(self.state)
        return net

    def _log_k3(self, net: nn.Module, grid: np.ndarray, weights: np.ndarray) -> torch.Tensor:
        """log K3[i, j, k, l] = log K3(u_l | a_{t-3} = u_i, a_{t-2} = u_j, a_{t-1} = u_k), normalised over l."""
        u = torch.as_tensor(grid, dtype=torch.float64) * (2.0 / self.half_width)
        n = len(grid)
        i_, j_, k_, l_ = torch.meshgrid(u, u, u, u, indexing="ij")
        logits = -net(torch.stack([i_, j_, k_, l_], dim=-1).reshape(-1, 4)).reshape(n, n, n, n)
        log_w = torch.log(torch.as_tensor(weights, dtype=torch.float64))
        return logits - torch.logsumexp(logits + log_w, dim=3, keepdim=True)

    def log_k3(self, grid: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
        if weights is None:
            raise ValueError("the neural triple kernel is normalised on the grid: pass the trapezoid weights")
        with torch.no_grad():
            return self._log_k3(self._net(), grid, weights).numpy()

    def q(self, xi4, grid, weights) -> float:
        return float(np.sum(xi4 * self.log_k3(grid, weights)) / max(np.sum(xi4), 1e-300))

    def m_step(self, xi4: np.ndarray, grid: np.ndarray, weights: np.ndarray) -> "NeuralTripleEnergyKernel":
        xi = torch.as_tensor(xi4, dtype=torch.float64)
        scale = 1.0 / max(float(xi.sum()), 1e-300)
        net = self._net()

        def q() -> torch.Tensor:
            return (xi * self._log_k3(net, grid, weights)).sum() * scale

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
                return replace(self, state={k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                               lr=new_lr, opt_state=_cpu(opt.state_dict()), accepted=True)
            lr *= 0.5
        return replace(self, lr=lr, opt_state=None, accepted=False)
