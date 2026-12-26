"""Grid BP and a neural energy kernel for chains whose state is a vector (E106).

The package's grid BP (bp_grid) is scalar. Here the state z of a frame lives on a product grid U (M points in D
dimensions), the transition kernel is an M x M row-stochastic matrix K[j, k] = P(next = u_k | now = u_j), and the
posterior of a chain of frames observed through the OU channel,

    x_k = alpha y_k + sqrt(Delta) xi_k,        y_k = a_k + sigma eta_k   (sigma = 0: the clean case),

is a hidden Markov model on the grid. Forward-backward on the grid gives E[a_k | x] exactly for the discretised chain;
with white noise, E[y_k | x] = E[a_k | x] + alpha sigma^2 (x_k - alpha E[a_k | x]) / (alpha^2 sigma^2 + Delta), because
(y_k, x_k) are jointly Gaussian given a_k and the conditional mean is linear in a_k.

The kernel E106 learns is a neural energy kernel, log K(z' | z) = E(z, z') - log sum_{u in U} E(z, u), with E a small
MLP on (z, z', z' - z): rows normalised over the grid (quadrature with equal weights; the constant cell volume cancels).
Two fits:

  fit_clean   clean maximum likelihood on observed transitions (z, z'), each z' scored by E(z, z') against the grid
              normaliser of its own source z (continuous data need not sit on the grid);
  fit_noise   a hidden chain plus white noise of learned sd, by the exact marginal likelihood of whole windows
              (forward algorithm in log space on the grid).

Both return EMA-free checkpoints {step: (state_dict, extra)} for selection on held-out data by the caller.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


# ----------------------------------------------------------------------------------------------- grids

def product_grid(lo, hi, size: int):
    """Equally spaced points on [lo_j, hi_j] per axis, `size` per axis; returns (U (M, D), axes list)."""
    lo, hi = np.atleast_1d(np.asarray(lo, float)), np.atleast_1d(np.asarray(hi, float))
    axes = [np.linspace(a, b, int(size)) for a, b in zip(lo, hi)]
    U = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(axes))
    return U, axes


def data_grid(train: np.ndarray, size: int, margin: float = 1.0):
    """The product grid over the training range +- margin per coordinate. train: (..., D)."""
    flat = np.asarray(train, float).reshape(-1, np.shape(train)[-1])
    return product_grid(flat.min(0) - margin, flat.max(0) + margin, size)


def soft_marginal(points: np.ndarray, U: np.ndarray, axes, max_points: int = 20000) -> np.ndarray:
    """log of the empirical marginal soft-binned onto the grid (Gaussian of one grid step per axis), normalised."""
    P = np.asarray(points, float).reshape(-1, U.shape[1])
    if len(P) > max_points:
        P = P[:: int(math.ceil(len(P) / max_points))]
    h = np.array([ax[1] - ax[0] for ax in axes])
    Pt, Ut = torch.as_tensor(P / h), torch.as_tensor(U / h)
    acc = []
    for i in range(0, len(Pt), 2048):
        acc.append(torch.logsumexp(-0.5 * torch.cdist(Pt[i:i + 2048], Ut) ** 2, 0))
    lp = torch.logsumexp(torch.stack(acc), 0)
    return (lp - torch.logsumexp(lp, 0)).numpy()


def stationary_log_pi(logK: np.ndarray, iters: int = 2000, tol: float = 1e-13) -> np.ndarray:
    """log of the stationary law of the row-stochastic exp(logK), by power iteration."""
    K = torch.as_tensor(np.exp(logK))
    p = torch.full((len(K),), 1.0 / len(K), dtype=K.dtype)
    for _ in range(iters):
        q = p @ K
        q = q / q.sum()
        if float((q - p).abs().max()) < tol:
            p = q
            break
        p = q
    return torch.log(torch.clamp(p, min=1e-300)).numpy()


# ----------------------------------------------------------------------------------------------- BP

@torch.no_grad()
def posterior_mean(X: np.ndarray, t: float, U: np.ndarray, logK: np.ndarray, log_pi: np.ndarray,
                   sigma2: float = 0.0, chunk: int = 256, dtype=torch.float64, device: str = "cpu") -> np.ndarray:
    """E[y | x] for noisy windows X (B, L, D) at level t (alpha = e^-t, Delta = 1 - e^-2t), by scaled forward-backward
    on the grid. sigma2 > 0: the hidden chain a is seen through white noise of variance sigma2 (see the module doc)."""
    X = np.asarray(X, float)
    if X.ndim == 2:
        X = X[:, :, None]
    a, d = math.exp(-t), 1.0 - math.exp(-2.0 * t)
    v = a * a * float(sigma2) + d
    Ut = torch.as_tensor(U, dtype=dtype, device=device)
    K = torch.as_tensor(np.exp(logK), dtype=dtype, device=device)
    KT = K.T.contiguous()
    pi = torch.as_tensor(np.exp(log_pi - np.max(log_pi)), dtype=dtype, device=device)
    out = np.empty_like(X)
    for s in range(0, len(X), chunk):
        Xb = torch.as_tensor(X[s:s + chunk], dtype=dtype, device=device)
        B, L, _ = Xb.shape
        logE = -((Xb[:, :, None, :] - a * Ut[None, None]) ** 2).sum(-1) / (2.0 * v)        # (B, L, M)
        E = torch.exp(logE - logE.amax(-1, keepdim=True))
        fwd = torch.empty_like(E)
        f = pi[None] * E[:, 0]
        f = f / f.sum(-1, keepdim=True)
        fwd[:, 0] = f
        for k in range(1, L):
            f = (f @ K) * E[:, k]
            f = f / f.sum(-1, keepdim=True)
            fwd[:, k] = f
        post = torch.empty_like(E)
        post[:, -1] = fwd[:, -1]
        bk = torch.ones_like(E[:, 0])
        for k in range(L - 2, -1, -1):
            bk = (E[:, k + 1] * bk) @ KT
            bk = bk / bk.sum(-1, keepdim=True)
            p = fwd[:, k] * bk
            post[:, k] = p / p.sum(-1, keepdim=True)
        ma = post @ Ut                                                                    # E[a | x], (B, L, D)
        my = ma + a * float(sigma2) * (Xb - a * ma) / v
        if not torch.isfinite(my).all():
            raise FloatingPointError("grid BP lost all mass")
        out[s:s + chunk] = my.cpu().numpy()
    return out


# ----------------------------------------------------------------------------------------------- kernel

class EnergyKernel(nn.Module):
    """log K(z' | z) = E(z, z') - logsumexp_{u in U} E(z, u); E an MLP on (z, z', z' - z), two hidden SiLU layers."""

    def __init__(self, U: np.ndarray, hidden: int = 64):
        super().__init__()
        self.register_buffer("U", torch.as_tensor(np.asarray(U, float), dtype=torch.float32))
        D = self.U.shape[1]
        self.net = nn.Sequential(nn.Linear(3 * D, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 1))

    def energy_pairs(self, z, zp):                         # (m, D), (m, D) -> (m,)
        return self.net(torch.cat([z, zp, zp - z], -1)).squeeze(-1)

    def energy_rows(self, z):                              # (m, D) -> (m, M): E(z_i, u_k)
        m, M, D = len(z), len(self.U), self.U.shape[1]
        zz, uu = z[:, None, :].expand(m, M, D), self.U[None].expand(m, M, D)
        return self.net(torch.cat([zz, uu, uu - zz], -1)).squeeze(-1)

    def log_matrix(self, rows: int = 512) -> torch.Tensor:  # (M, M), rows normalised; differentiable
        out = []
        for i in range(0, len(self.U), rows):
            e = self.energy_rows(self.U[i:i + rows])
            out.append(e - torch.logsumexp(e, 1, keepdim=True))
        return torch.cat(out)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@dataclass(frozen=True)
class FitConfig:
    hidden: int = 64
    lr: float = 3e-3
    batch: int = 256               # transitions (clean) or windows (noise)
    checkpoints: tuple = (250, 500, 1000, 2000, 4000)
    seed: int = 0
    sigma0: float = 0.3            # fit_noise: initial white-noise sd
    sigma_min: float = 1e-3        # fit_noise: floor on the learned sd


def _cosine(opt, steps):
    return torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)


def fit_clean(A: np.ndarray, U: np.ndarray, cfg: FitConfig, device: str = "cpu") -> tuple[EnergyKernel, dict]:
    """Clean ML on the transitions of windows A (n, L, D). Returns (model, {step: state_dict}), both on the CPU. The initial
    weights and the mini-batches are drawn on the CPU whatever the device."""
    A = np.asarray(A, float)
    if A.ndim == 2:
        A = A[:, :, None]
    torch.manual_seed(cfg.seed)
    ker = EnergyKernel(U, cfg.hidden).to(device)
    steps = max(cfg.checkpoints)
    opt = torch.optim.Adam(ker.parameters(), lr=cfg.lr)
    sch = _cosine(opt, steps)
    src = torch.as_tensor(A[:, :-1].reshape(-1, A.shape[2]), dtype=torch.float32, device=device)
    dst = torch.as_tensor(A[:, 1:].reshape(-1, A.shape[2]), dtype=torch.float32, device=device)
    g = torch.Generator().manual_seed(cfg.seed)
    saved = {}
    for step in range(1, steps + 1):
        j = torch.randint(len(src), (min(cfg.batch, len(src)),), generator=g).to(device)
        z, zp = src[j], dst[j]
        loss = -(ker.energy_pairs(z, zp) - torch.logsumexp(ker.energy_rows(z), 1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()
        if step in cfg.checkpoints:
            saved[step] = ({k: v.detach().cpu().clone() for k, v in ker.state_dict().items()},
                           {"sigma2": 0.0, "loss": float(loss.detach())})
    return ker.cpu(), saved


def fit_noise(A: np.ndarray, U: np.ndarray, log_pi: np.ndarray, cfg: FitConfig) -> tuple[EnergyKernel, dict]:
    """Hidden chain a with an energy kernel, y = a + sigma eta, by the exact marginal likelihood of windows A (n, L, D)
    (forward algorithm on the grid in log space). Returns (model, {step: (state_dict, {"sigma2": ...})})."""
    A = np.asarray(A, float)
    if A.ndim == 2:
        A = A[:, :, None]
    torch.manual_seed(cfg.seed)
    ker = EnergyKernel(U, cfg.hidden)
    log_s = nn.Parameter(torch.tensor(math.log(cfg.sigma0)))
    steps = max(cfg.checkpoints)
    opt = torch.optim.Adam(list(ker.parameters()) + [log_s], lr=cfg.lr)
    sch = _cosine(opt, steps)
    At = torch.as_tensor(A, dtype=torch.float32)
    lpi = torch.as_tensor(log_pi, dtype=torch.float32)
    g = torch.Generator().manual_seed(cfg.seed)
    D = At.shape[2]
    saved = {}
    for step in range(1, steps + 1):
        y = At[torch.randint(len(At), (min(cfg.batch, len(At)),), generator=g)]
        s2 = torch.exp(2 * log_s) + cfg.sigma_min ** 2
        logE = (-((y[:, :, None, :] - ker.U[None, None]) ** 2).sum(-1) / (2 * s2)
                - 0.5 * D * torch.log(2 * math.pi * s2))
        logK = ker.log_matrix()
        lf = lpi[None] + logE[:, 0]
        for k in range(1, y.shape[1]):
            lf = torch.logsumexp(lf[:, :, None] + logK[None], 1) + logE[:, k]
        loss = -torch.logsumexp(lf, 1).mean() / y.shape[1]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()
        if step in cfg.checkpoints:
            saved[step] = (copy.deepcopy(ker.state_dict()),
                           {"sigma2": float(torch.exp(2 * log_s.detach()) + cfg.sigma_min ** 2), "loss": float(loss.detach())})
    return ker, saved


@torch.no_grad()
def log_matrix_of(ker: EnergyKernel, state: dict) -> np.ndarray:
    ker.load_state_dict(state)
    return ker.log_matrix().double().numpy()
