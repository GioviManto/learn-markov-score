"""BP with a first-order kernel plus a learned correction (E81).

The score of data that are only approximately first-order Markov is split in two:

    eps_hat(x, t) = eps_BP(x, t) + r_phi(x, eps_BP(x, t), t),

where eps_BP is the noise predicted by belief propagation with a FIXED first-order kernel (the posterior mean turned
into a predicted noise, eps = (x - alpha m) / sqrt(Delta)) and r_phi is a network trained by ordinary denoising score
matching, E || eps_BP + r_phi - z ||^2, on clean sequences with fresh noise. The kernel is never differentiated.

Two properties are built in and tested (tests/test_hybrid.py):
  * the network's last layer starts at zero, so before any training the hybrid IS BP (checkpoint 0);
  * the network sees eps_BP as a second input channel, so a correction can depend on what BP already inferred from the
    whole sequence, even when the network itself only looks at a window.

BP runs inside the training loop on every fresh batch. `bp_eps` calls the package's one grid recursion
(bp_grid.grid_bp_batch) with a per-example level: its arithmetic broadcasts over (B, 1, 1) arrays of alpha and Delta,
so there is no second implementation of the sweep; the test holds the mixed-level call equal to the per-level calls.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

from markov_score.bp_grid import grid_bp_batch
from markov_score.nn_torch import FastConv1d, TimeFeatures


def bp_eps(grid, weights, log_k, log_mu, X: np.ndarray, t) -> np.ndarray:
    """Noise predicted by BP with the kernel `log_k`, for rows of X at level(s) t (a scalar or one level per row)."""
    X = np.asarray(X, dtype=float)
    tt = np.broadcast_to(np.asarray(t, dtype=float), (X.shape[0],)).astype(float)
    al, de = np.exp(-tt)[:, None, None], (1.0 - np.exp(-2.0 * tt))[:, None, None]
    out = np.empty_like(X)
    for s in range(0, X.shape[0], 256):                     # alpha and Delta are per row: chunk both together
        sl = slice(s, s + 256)
        m = grid_bp_batch(grid, weights, log_k, X[sl], al[sl], de[sl], log_mu=log_mu, chunk=None)[0]
        out[sl] = (X[sl] - al[sl, :, 0] * m) / np.sqrt(de[sl, :, 0])
    return out


class HybridBiGRU(nn.Module):
    """markov_score.nn_torch.BiGRU with a second input channel (BP's predicted noise) and a zero last layer."""

    def __init__(self, hidden: int = 32, n_freq: int = 4):
        super().__init__()
        self.tf = TimeFeatures(n_freq)
        self.inp = nn.Linear(2 + self.tf.dim, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(2 * hidden + 2, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, e, t):
        B, L = x.shape
        xe = torch.stack([x, e], dim=2)
        tfeat = self.tf(t)[:, None, :].expand(B, L, -1)
        h = torch.tanh(self.inp(torch.cat([xe, tfeat], dim=2)))
        h, _ = self.gru(h)
        return self.head(torch.cat([h, xe], dim=2))[:, :, 0]


class HybridWindow(nn.Module):
    """markov_score.nn_torch.WindowHead on two channels (x and BP's predicted noise), with a zero last layer."""

    def __init__(self, radius: int = 4, width: int = 64, n_freq: int = 4):
        super().__init__()
        self.tf = TimeFeatures(n_freq)
        self.radius = radius
        self.conv = FastConv1d(2, width, 2 * radius + 1, padding=radius)
        self.tproj = nn.Linear(self.tf.dim, width)
        self.mlp = nn.Sequential(nn.Tanh(), FastConv1d(width, width, 1), nn.Tanh(), FastConv1d(width, 1, 1))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x, e, t):
        h = self.conv(torch.stack([x, e], dim=1)) + self.tproj(self.tf(t))[:, :, None]
        return self.mlp(h)[:, 0, :]


ARCHS = {"bigru": HybridBiGRU, "window": HybridWindow}


def build(arch: str, seed: int, **hp) -> nn.Module:
    """The correction network; its initial weights depend on `seed` only."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return ARCHS[arch](**hp)


@dataclass
class HybridConfig:
    steps: int = 32_000
    batch_size: int = 64
    lr: float = 1e-3
    grad_clip: float = 1.0
    checkpoints: tuple = (0, 500, 1000, 2000, 4000, 8000, 16000, 32000)
    seed: int = 0
    t_levels: tuple = field(default_factory=tuple)


def train(model: nn.Module, A: np.ndarray, base_eps, cfg: HybridConfig) -> dict:
    """E03's recipe (nn_torch.train: Adam, gradient clip, a level per example, fresh noise every step) for the correction.

    `base_eps(X, t)` returns BP's predicted noise for a batch (rows of X at the levels t). Returns {step: state dict} at
    the checkpoints; step 0 is the untrained network, whose correction is exactly zero.
    """
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    saved = {}
    if 0 in cfg.checkpoints:
        saved[0] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.train()
    A = np.asarray(A, dtype=float)
    for step in range(1, cfg.steps + 1):
        idx = rng.integers(0, len(A), size=min(cfg.batch_size, len(A)))
        t_np = rng.choice(cfg.t_levels, size=len(idx)).astype(float)
        z_np = rng.standard_normal((len(idx), A.shape[1]))
        x_np = np.exp(-t_np)[:, None] * A[idx] + np.sqrt(1.0 - np.exp(-2.0 * t_np))[:, None] * z_np
        e_np = base_eps(x_np, t_np)
        x = torch.as_tensor(x_np, dtype=torch.float32)
        e = torch.as_tensor(e_np, dtype=torch.float32)
        z = torch.as_tensor(z_np, dtype=torch.float32)
        t = torch.as_tensor(t_np, dtype=torch.float32)
        loss = ((e + model(x, e, t) - z) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.grad_clip:
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        if step in cfg.checkpoints:
            saved[step] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return saved


@torch.no_grad()
def posterior_mean(model: nn.Module, X: np.ndarray, t: float, eps_bp: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """E[a | x_t] of the hybrid, (x - sqrt(Delta) (eps_BP + r)) / alpha, in float64; `eps_bp` is BP's part for X."""
    model.eval()
    alpha, delta = math.exp(-t), 1.0 - math.exp(-2.0 * t)
    X = np.asarray(X, dtype=float)
    out = np.empty_like(X)
    for s in range(0, len(X), chunk):
        x = torch.as_tensor(X[s:s + chunk], dtype=torch.float32)
        e = torch.as_tensor(np.asarray(eps_bp[s:s + chunk]), dtype=torch.float32)
        r = model(x, e, torch.full((x.shape[0],), float(t))).double().numpy()
        out[s:s + chunk] = (X[s:s + chunk] - math.sqrt(delta) * (np.asarray(eps_bp[s:s + chunk], dtype=float) + r)) / alpha
    return out


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
