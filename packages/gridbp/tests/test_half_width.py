"""The automatic grid has to cover the data it is fitted on, spikes included, without following the noise."""
import numpy as np
import pytest
from gridbp import grids


def _data(n=64, seed=0, r=(0.05, 0.05, 0.2, 0.8)):
    rng = np.random.default_rng(seed)
    a, r = rng.standard_normal((n, 32)), np.resize(np.array(r), n)
    al = 1 / np.sqrt(1 + r ** 2)
    return a, al, (al * r) ** 2, rng.standard_normal((n, 32))


def _noisy(a, al, de, z):
    return al[:, None] * a + np.sqrt(de)[:, None] * z


@pytest.mark.parametrize("row", [0, 2])                                  # a spike in a quiet sequence, and in a noisier one
def test_a_spike_is_on_the_grid_whatever_the_noise_of_its_sequence(row):
    a, al, de, z = _data()
    a[row, 5] = 12.0
    assert grids.data_half_width(_noisy(a, al, de, z), al, de) >= 12.0


def test_noise_does_not_widen_the_grid():
    """Sequences with noise twenty times the signal reach |x| / alpha near 90; the clean values stay below 5."""
    for seed in range(5):
        a, al, de, z = _data(2048, seed, (0.3, 1.0, 5.0, 20.0))
        assert grids.data_half_width(_noisy(a, al, de, z), al, de) <= 7.0


def test_one_noise_level_for_all_is_unchanged_by_the_order_of_the_sequences():
    a, al, de, z = _data(r=(0.2,))
    X = _noisy(a, al, de, z)
    assert grids.data_half_width(X, al, de) == grids.data_half_width(X[::-1], al, de)
