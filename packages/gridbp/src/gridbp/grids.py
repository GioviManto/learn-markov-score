"""Grids chosen from the data instead of by hand.

Two numbers describe a global grid: the half-width A and the number of points N. Both are numerical settings, not model
choices, so a rule can set them and a convergence check can confirm them:

* A covers the clean values the data can come from. A noisy value x = alpha a + sqrt(delta) z points at a = x / alpha with
  uncertainty r = sqrt(delta) / alpha, so only the sharpest quarter of the sequences is asked for the range, and the
  standard deviation of a (noise subtracted) guards the case where every sequence is noisy.
* the spacing h only has to resolve the narrowest factor, the likelihood at the smallest noise level, of width r_min.
  The trapezoid rule converges faster than any power of h on smooth integrands that vanish at the ends, so h of the
  order of r_min is a sensible start; `converge` then doubles N until the answer stops moving, which is what catches a
  kernel with a kink or a spike.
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


def data_half_width(X, alpha, delta, *, sharp_frac=0.25, margin=1.25, n_sd=5.0, round_to=0.5) -> float:
    X = np.atleast_2d(np.asarray(X, float))
    al = np.broadcast_to(np.asarray(alpha, float), (len(X),))
    de = np.broadcast_to(np.asarray(delta, float), (len(X),))
    r = np.sqrt(de) / al
    sharp = r <= np.quantile(r, sharp_frac) + 1e-12
    reach = float(np.max(np.abs(X[sharp]) / al[sharp][:, None]))
    var = float(np.sum((X ** 2 - de[:, None]) * (al ** 2)[:, None]) / np.sum(np.broadcast_to((al ** 4)[:, None], X.shape)))
    a = max(margin * reach, n_sd * np.sqrt(max(var, 1e-6)))
    return float(np.ceil(a / round_to) * round_to)


def start_points(half_width: float, alpha, delta, *, steps_per_sd=1.0, n_min=33) -> int:
    r_min = float(np.min(np.sqrt(np.asarray(delta, float)) / np.asarray(alpha, float)))
    n = int(np.ceil(2 * half_width * steps_per_sd / r_min)) + 1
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
