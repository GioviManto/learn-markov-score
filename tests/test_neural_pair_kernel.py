"""The neural pair-state kernel of E105: columns are densities, the M-step never lowers Q, never mutates its input,
and it recovers a known two-lag Gaussian kernel from exact triple counts (so it can represent what the AR(2) arm does)."""

from __future__ import annotations

import numpy as np

from markov_score.ar2_kernel import Ar2MixtureKernel
from markov_score.bp_grid import make_grid
from markov_score.neural_pair_kernel import NeuralPairEnergyKernel
from markov_score.pair_bp import stationary_pair


def _truth():
    return Ar2MixtureKernel(phi=np.array([0.5, 0.3]), pi=np.array([1.0]), mu=np.array([0.0]), s2=np.array([0.3]))


def _triples(k, grid, w, n=10**5):
    lk2 = k.log_k2(grid, w)
    mu2 = stationary_pair(lk2, w)
    xi = np.exp(lk2) * mu2[None] * w[:, None, None] * w[None, :, None] * w[None, None, :]
    return xi / xi.sum() * n


def test_columns_are_densities_and_init_is_uniform():
    grid, w = make_grid(4.0, 21)
    k = NeuralPairEnergyKernel.init(hidden=8, seed=0, half_width=4.0)
    lk2 = k.log_k2(grid, w)
    np.testing.assert_allclose(np.einsum("kji,k->ji", np.exp(lk2), w), 1.0, atol=1e-10)
    assert np.ptp(lk2) < 1e-12


def test_m_step_never_lowers_q_never_mutates_and_learns_the_ar2():
    grid, w = make_grid(4.0, 21)
    xi = _triples(_truth(), grid, w)
    k = NeuralPairEnergyKernel.init(hidden=16, seed=1, half_width=4.0, lr=3e-2, n_inner=10)
    theta0 = k.theta.copy()
    ks = [k]
    for _ in range(120):
        ks.append(ks[-1].m_step(xi, grid, w))
    np.testing.assert_array_equal(k.theta, theta0)
    qs = [kk.q(xi, grid, w) for kk in ks]
    assert all(b >= a - 1e-9 for a, b in zip(qs, qs[1:]))
    assert qs[-1] > qs[0] + 0.3
    q_true = _truth().q(xi, grid, w)
    assert qs[-1] > q_true - 0.15          # close to the true kernel's own log-likelihood
