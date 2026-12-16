"""Two-threshold dwell times and pooled correlations of measured sequences (E125, E128, E100).

A sequence is in the LOW state from the moment it goes below `lo` until it first goes above `hi`, and in the HIGH state
from the moment it goes above `hi` until it first goes below `lo` (two thresholds, so that noise around one level does
not count as switching). A dwell is complete when the other state is entered; the first dwell of each sequence (whose
start is not seen) and the last (whose end is not seen) are dropped.
"""
from __future__ import annotations

import numpy as np


def dwells(y: np.ndarray, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    """Complete dwell lengths (in steps) in the low and the high state of one sequence."""
    y = np.asarray(y, float)
    s = np.full(len(y), -1, dtype=np.int8)
    s[y < lo] = 0
    s[y > hi] = 1
    idx = np.flatnonzero(s >= 0)
    if len(idx) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    st = s[idx]
    entry = idx[np.r_[True, st[1:] != st[:-1]]]       # first index of each run of one state (among labelled points)
    state = s[entry]
    lengths = np.diff(entry)                          # dwell k runs from entry[k] to entry[k + 1]
    lengths, state = lengths[1:], state[1:-1]         # drop the first dwell (start unseen); the last has no end
    return lengths[state == 0].astype(int), lengths[state == 1].astype(int)


def pooled_dwells(Y: np.ndarray, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    out = [dwells(y, lo, hi) for y in np.atleast_2d(Y)]
    return (np.concatenate([o[0] for o in out]) if out else np.zeros(0, int),
            np.concatenate([o[1] for o in out]) if out else np.zeros(0, int))


def summary(d: np.ndarray, prefix: str) -> dict:
    d = np.asarray(d, float)
    if len(d) == 0:
        return {f"{prefix}_n": 0, f"{prefix}_mean": np.nan, f"{prefix}_cv": np.nan, f"{prefix}_rate": np.nan}
    m = float(d.mean())
    return {f"{prefix}_n": int(len(d)), f"{prefix}_mean": m, f"{prefix}_cv": float(d.std() / m) if m > 0 else np.nan,
            f"{prefix}_rate": 1.0 / m}


def dwell_row(Y: np.ndarray, lo: float, hi: float, tag: str = "") -> dict:
    a, b = pooled_dwells(Y, lo, hi)
    return {**summary(a, f"{tag}low"), **summary(b, f"{tag}high")}


def acf(Y: np.ndarray, rmax: int) -> np.ndarray:
    """C(r) / C(0) for r = 0 ... rmax, pooled over sequences, with the pooled mean and variance."""
    Y = np.atleast_2d(np.asarray(Y, float))
    m, v = Y.mean(), Y.var()
    Z = Y - m
    rmax = min(int(rmax), Y.shape[1] - 1)
    return np.array([1.0] + [float(np.mean(Z[:, r:] * Z[:, :-r]) / v) for r in range(1, rmax + 1)])


def bootstrap_mean_band(d: np.ndarray, draws: int = 2000, q=(0.05, 0.95), seed: int = 0) -> tuple[float, float]:
    d = np.asarray(d, float)
    if len(d) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (draws, len(d)))].mean(1)
    return float(np.quantile(means, q[0])), float(np.quantile(means, q[1]))


def empirical_log_mu(grid: np.ndarray, w: np.ndarray, values: np.ndarray, bw: float = 0.2) -> np.ndarray:
    """log density on the grid of a Gaussian KDE of `values` (E124's 'empirical' first-site law)."""
    v = np.asarray(values, float).ravel()
    dens = np.zeros(len(grid))
    for s in range(0, len(v), 4096):
        dens += np.exp(-0.5 * ((grid[:, None] - v[None, s:s + 4096]) / bw) ** 2).sum(1)
    dens = dens / np.sum(dens * w)
    return np.log(np.maximum(dens, 1e-300))
