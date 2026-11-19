"""E88 helpers: the amended noise estimator and the OASIS deconvolution."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import e88_spikefinder as e88  # noqa: E402


def test_noise_sd_on_a_geometric_chain():
    rng = np.random.default_rng(0)
    g, n, sigma = 0.92, 200_000, 0.3
    c = np.zeros(n)
    jumps = rng.random(n) < 0.05
    for k in range(1, n):
        c[k] = g * c[k - 1] + 0.1 * rng.standard_normal() + 2.0 * jumps[k]
    F = c + sigma * rng.standard_normal(n)
    assert abs(e88.noise_sd(F) - sigma) / sigma < 0.05


def test_oasis_recovers_noiseless_spikes():
    g = 0.9
    s = np.zeros(300); s[[10, 50, 51, 200]] = [1.0, 2.0, 0.5, 1.5]
    c = np.zeros_like(s)
    for k in range(len(s)):
        c[k] = (g * c[k - 1] if k else 0.0) + s[k]
    assert np.allclose(e88.oasis_ar1(c, g), s, atol=1e-10)


def test_rolling_percentile_constant():
    x = np.full(1000, 3.0)
    assert np.allclose(e88.rolling_percentile(x, 101, 10.0), 3.0)
