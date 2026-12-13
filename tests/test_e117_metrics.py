"""E117's gate G2: the memorization metrics see copies and do not flag held-out data."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import e117_memorization_dynamics as e117  # noqa: E402


def _ar1(rng, m, L=32, rho=0.9):
    x = np.empty((m, L))
    x[:, 0] = rng.standard_normal(m)
    for i in range(1, L):
        x[:, i] = rho * x[:, i - 1] + np.sqrt(1 - rho * rho) * rng.standard_normal(m)
    return x


def test_copies_are_flagged():
    rng = np.random.default_rng(0)
    A, H = _ar1(rng, 64), _ar1(rng, 256)
    G = A[rng.integers(0, 64, 256)] + 0.01 * rng.standard_normal((256, 32))
    m = e117.mem_metrics(G, A, H)
    assert m["f_mem"] > 0.9 and m["nn_kl"] > 1.0 and m["med_ratio"] < 0.1


def test_held_out_data_are_not_flagged():
    rng = np.random.default_rng(1)
    A, H, G = _ar1(rng, 64), _ar1(rng, 256), _ar1(rng, 256)
    m = e117.mem_metrics(G, A, H)
    assert m["f_mem"] < 0.05 and m["nn_kl"] < 0.1 and 0.8 < m["med_ratio"] < 1.25


def test_nn_two_orders_the_two_nearest():
    S = np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
    d1, d2 = e117.nn_two(np.array([[0.9, 0.0]]), S)
    assert np.allclose([d1[0], d2[0]], [0.1, 0.9])
