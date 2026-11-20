"""E92 helpers: the memorization metric and the empirical (memorizing) denoiser."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import e92_memorization as e92  # noqa: E402


def test_copies_are_memorized_and_fresh_draws_are_not():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((50, 32))
    H = rng.standard_normal((50, 32))
    copies = A[rng.integers(0, 50, 200)] + 1e-3 * rng.standard_normal((200, 32))
    m = e92.memorization(copies, A, H)
    assert m["frac_mem"] == 1.0 and m["frac_mem_held"] == 0.0 and m["med_ratio"] < 0.01
    fresh = rng.standard_normal((200, 32))
    m = e92.memorization(fresh, A, H)
    assert m["frac_mem"] == 0.0 and 0.8 < m["med_ratio"] < 1.25


def test_empirical_mean_returns_the_nearest_training_sequence_at_small_noise():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((20, 32))
    mean = e92.empirical_mean_fn(A)
    t = 0.005
    al, de = np.exp(-t), 1 - np.exp(-2 * t)
    X = al * A[:5] + np.sqrt(de) * rng.standard_normal((5, 32))
    assert np.allclose(mean(X, t), A[:5], atol=1e-6)
