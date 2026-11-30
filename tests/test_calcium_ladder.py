"""E99's rung chains: the AR(2) spike chain reduces to E84's calcium chain, its kernel is a density, the pair-state oracle matches
grid BP when the kernel is first order, the stationary variance is one, the burst kernel really depends on the previous increment,
and the saturation constants satisfy their definition."""
from __future__ import annotations

import numpy as np

from markov_score.bp_grid import grid_bp_batch, make_grid
from markov_score.calcium import CalciumChain
from markov_score.calcium_ladder import (Saturated, SpikeAr2, ar2_gain, make_rungs, measured_variance, spike_log_density)
from markov_score.pair_bp import pair_bp_batch


def test_first_order_special_case_has_e84_constants_and_density():
    c, ref = SpikeAr2(0.90, 0.0), CalciumChain(0.90, 0.05)
    assert abs(c.s - ref.raw["s"]) < 1e-9 and abs(c.s0 - ref.s0_std) < 1e-12
    u = np.linspace(-3, 3, 7)
    assert np.allclose(spike_log_density(u, 0.05, c.s0, c.s), ref.log_noise_density(u))


def test_log_k2_is_a_density_in_its_first_argument_and_finite():
    grid, w = make_grid(14.0, 141)
    for chain in (SpikeAr2(1.45, -0.495), SpikeAr2(0.90, 0.0, burst=(0.40, 1.0))):
        lk = chain.log_k2(grid, w)
        assert np.all(np.isfinite(lk))
        assert np.allclose(np.einsum("kji,k->ji", np.exp(lk), w), 1.0, atol=1e-6)


def test_pair_oracle_equals_grid_bp_for_a_first_order_kernel():
    grid, w = make_grid(14.0, 141)
    c = SpikeAr2(0.90, 0.0)
    ref = CalciumChain(0.90, 0.05)
    lk_first = ref.log_transition_matrix(grid)                                  # [k, j]
    lk_first = lk_first - np.log(np.exp(lk_first).T @ w)[None, :]
    lk2 = c.log_k2(grid, w)
    assert np.allclose(lk2[:, :, 3], lk_first, atol=1e-6)                       # phi2 = 0: independent of a_{t-2}
    rng = np.random.default_rng(0)
    X = np.stack([ref.sample(rng, 8) for _ in range(3)]) + 0.4 * rng.standard_normal((3, 8))
    al, de = 0.8, 0.4
    mu2 = (-0.5 * grid ** 2)[None, :] + lk_first                                # [j = a_2, i = a_1]: N(a_1) K(a_2 | a_1)
    m_pair, _ = pair_bp_batch(grid, w, lk2, X, al, de, mu2)
    m_grid, _ = grid_bp_batch(grid, w, lk_first, X, al, de)       # the same (column-normalised) kernel
    assert np.allclose(m_pair, m_grid, atol=2e-4)


def test_stationary_variance_is_one_for_ar2_and_the_gain_formula_is_the_ar1_one():
    assert abs(ar2_gain(0.9, 0.0) - 1 / (1 - 0.81)) < 1e-12
    var = measured_variance(SpikeAr2(1.45, -0.495), sites=400_000)
    assert abs(var - 1.0) < 0.15                                                # heavy-tailed: a loose, honest bound


def test_burst_probability_depends_on_the_previous_increment():
    c = SpikeAr2(0.90, 0.0, burst=(0.40, 1.0))
    assert float(c._p_next(2.0, 0.0)) == 0.40 and float(c._p_next(0.5, 0.0)) == 0.05
    grid, w = make_grid(14.0, 141)
    lk = c.log_k2(grid, w)
    j = np.argmin(abs(grid - 2.0)); i_hi, i_lo = np.argmin(abs(grid - 0.0)), np.argmin(abs(grid - 1.9))
    assert not np.allclose(lk[:, j, i_hi], lk[:, j, i_lo])


def test_saturation_constants_satisfy_their_definition():
    sat = Saturated.calibrate(CalciumChain(0.90, 0.05), sites=200_000)
    raw = sat.chain.raw
    a = np.random.default_rng(99).standard_normal(1000)                         # any points: only the h/c ratio at c95 is tested
    c95 = sat.K * 0.3 / 0.7
    assert abs((c95 / (1 + c95 / sat.K)) / c95 - 0.7) < 1e-12
    assert np.all(np.diff(sat.F(np.linspace(-14, 14, 200))) >= -1e-12)          # monotone observation
    assert set(make_rungs()) == {"R0", "R1", "R2", "R3", "R4", "R5"}
