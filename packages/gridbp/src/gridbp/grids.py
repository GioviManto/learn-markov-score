"""Grids chosen from the data instead of by hand.

Two numbers describe a global grid: the half-width A and the number of points N. Both are numerical settings, not model
choices, so a rule can set them and a convergence check can confirm them:

* A covers the clean values the data can come from. A noisy value x = alpha a + sqrt(delta) z points at a = x / alpha with
  uncertainty r = sqrt(delta) / alpha, so the sharpest quarter of the sequences gives the range. The other sequences count
  where a value stands clear of its noise, |x| / alpha - 5 r: data with rare large spikes may have the largest one there.
  The standard deviation of a (noise subtracted) guards the case where every sequence is noisy.
* the spacing h has to resolve the two factors that are integrated: the likelihood at the smallest noise level, of width
  r_min, and the transition, of width q (the standard deviation of a step given the previous value, read from the lag-one
  covariance). The trapezoid rule converges faster than any power of h on smooth integrands that vanish at the ends: one
  step per r_min already integrates a Gaussian to 5e-9. The kernel is not known to be smooth, so it gets three steps.
  `converge` then doubles N until the answer stops moving, which is what catches a kink or a spike.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    points: np.ndarray
    weights: np.ndarray

    @property
    def n(self) -> int:
        return len(self.points)

    @property
    def half_width(self) -> float:
        return float(np.max(np.abs(self.points)))


def uniform(half_width: float, n: int) -> Grid:
    g = np.linspace(-half_width, half_width, int(n))
    w = np.full(int(n), g[1] - g[0])
    w[[0, -1]] *= 0.5
    return Grid(g, w)


def data_half_width(X, alpha, delta, *, sharp_frac=0.25, margin=1.25, n_sd=5.0, clear=5.0, round_to=0.5) -> float:
    X = np.atleast_2d(np.asarray(X, float))
    al = np.broadcast_to(np.asarray(alpha, float), (len(X),))
    de = np.broadcast_to(np.asarray(delta, float), (len(X),))
    r = np.sqrt(de) / al
    sharp = r <= np.quantile(r, sharp_frac) + 1e-12
    size = np.abs(X) / al[:, None]
    reach = float(max(np.max(size[sharp]), np.max(size - clear * r[:, None])))
    var = float(np.sum((X ** 2 - de[:, None]) * (al ** 2)[:, None]) / np.sum(np.broadcast_to((al ** 4)[:, None], X.shape)))
    a = max(margin * reach, n_sd * np.sqrt(max(var, 1e-6)))
    return float(np.ceil(a / round_to) * round_to)


def step_sd(X, alpha, delta) -> float:
    """Standard deviation of a clean step given the previous value, from the noise-corrected variance and lag-one covariance."""
    X = np.atleast_2d(np.asarray(X, float))
    al = np.broadcast_to(np.asarray(alpha, float), (len(X),))[:, None]
    de = np.broadcast_to(np.asarray(delta, float), (len(X),))[:, None]
    c0 = float(np.sum((X ** 2 - de) * al ** 2) / np.sum(np.broadcast_to(al ** 4, X.shape)))
    c1 = float(np.sum(X[:, 1:] * X[:, :-1] * al ** 2) / np.sum(np.broadcast_to(al ** 4, X[:, 1:].shape)))
    c0 = max(c0, 1e-6)
    return float(np.sqrt(c0 * max(1.0 - (c1 / c0) ** 2, 0.02)))


def start_points(half_width: float, X, alpha, delta, *, per_noise=1.0, per_step=3.0, n_min=33) -> int:
    r_min = float(np.min(np.sqrt(np.asarray(delta, float)) / np.asarray(alpha, float)))
    h = min(r_min / per_noise, step_sd(X, alpha, delta) / per_step)
    n = int(np.ceil(2 * half_width / h)) + 1
    return max(n_min, n | 1)


def converge(evaluate, half_width: float, n0: int, *, tol: float, n_max: int = 1601):
    """Double N until `evaluate(grid)` (any array) moves by less than `tol` in root-mean-square between N and 2N - 1.
    Returns (grid, trace): the COARSER of the last agreeing pair, and [(N, rms change to the next)]."""
    n, trace = int(n0), []
    cur = np.asarray(evaluate(uniform(half_width, n)))
    while 2 * n - 1 <= n_max:
        nxt = np.asarray(evaluate(uniform(half_width, 2 * n - 1)))
        gap = float(np.sqrt(np.mean((nxt - cur) ** 2)))
        trace.append((n, gap))
        if gap <= tol:
            return uniform(half_width, n), trace
        n, cur = 2 * n - 1, nxt
    return uniform(half_width, n), trace
