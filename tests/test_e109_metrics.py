"""E109's generation metrics, sampler and measured-window denoiser."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import e109_generation_paper as e109  # noqa: E402
from markov_score import gen_metrics as gm  # noqa: E402
from markov_score.bp_grid import grid_bp_batch, make_grid  # noqa: E402
from markov_score.priors import LaplaceAR1  # noqa: E402

CFG = dict(acf_lags=8, n_proj=32, energy_max=200)


def _ar1(rng, m, L, rho):
    x = np.empty((m, L))
    x[:, 0] = rng.standard_normal(m)
    for k in range(1, L):
        x[:, k] = rho * x[:, k - 1] + np.sqrt(1 - rho * rho) * rng.standard_normal(m)
    return x


def test_acf_of_ar1_is_rho_power():
    x = _ar1(np.random.default_rng(0), 4000, 32, 0.8)
    a = e109._acf(x, 3)[:, 0]
    assert np.allclose(a, [0.8, 0.64, 0.512], atol=0.02)


def test_crossings_alternating_and_constant():
    alt = np.tile([1.0, -1.0], (5, 8))
    assert e109._crossings(alt, np.array([0.0]))[0] == 1.0
    assert e109._crossings(np.ones((5, 16)), np.array([0.0]))[0] == 0.0


def test_energy_distance_matches_reference_and_vanishes_on_equal_samples():
    rng = np.random.default_rng(1)
    G, R = rng.standard_normal((150, 6)), rng.standard_normal((150, 6)) + 0.7
    assert e109._energy(G, R, 200, 0) == pytest.approx(gm.energy_distance(G, R, max_n=200, seed=0), rel=1e-9)
    assert abs(e109._energy(G, G, 200, 0)) < 1e-9
    assert e109._energy(G, R, 200, 0) > 0.1


def test_gen_metrics_zero_on_identical_samples_and_vector_states():
    rng = np.random.default_rng(2)
    for X in (rng.standard_normal((64, 16)), rng.standard_normal((64, 16, 2))):
        m = e109.gen_metrics(X, X, CFG, 0)
        for key in ("w1", "pair_sw2", "acf_err", "cross_err", "sw2"):
            assert m[key] == pytest.approx(0.0, abs=1e-12), key
        assert abs(m["energy"]) < 1e-9


def test_gen_metrics_see_a_wrong_correlation():
    rng = np.random.default_rng(3)
    R = _ar1(rng, 2000, 32, 0.85)
    good, bad = _ar1(rng, 2000, 32, 0.85), _ar1(rng, 2000, 32, 0.3)
    mg, mb = e109.gen_metrics(good, R, CFG, 0), e109.gen_metrics(bad, R, CFG, 0)
    assert mb["pair_sw2"] > 3 * mg["pair_sw2"]
    assert mb["acf_err"] > 0.4 > mg["acf_err"]


def test_generate_any_shape_matches_ancestral_on_iid_gaussian():
    from markov_score import ancestral as an
    pm = lambda X, t: np.exp(-t) * X                          # exact posterior mean for iid N(0, 1) data  # noqa: E731
    lv = np.geomspace(3.0, 0.005, 101)
    a = e109.generate(pm, (256, 8), lv, np.random.default_rng(4))
    b = an.generate(pm, 256, 8, lv, np.random.default_rng(4))
    assert np.array_equal(a, b)
    c = e109.generate(pm, (256, 8, 2), lv, np.random.default_rng(5))
    assert c.shape == (256, 8, 2) and 0.85 < c.var() < 1.1


def test_measured_pm_gives_e88_kernel_dsm():
    import e88_spikefinder as e88
    grid, w = make_grid(8.0, 201)
    lk = LaplaceAR1(0.85).log_transition_matrix(grid)
    rng = np.random.default_rng(6)
    W = _ar1(rng, 24, 12, 0.85) + 0.3 * rng.standard_normal((24, 12))
    S = np.where(np.arange(24) < 12, 0.3, 0.45)
    xi = {t: rng.standard_normal(W.shape) for t in e88.T_SCHEDULE}
    want = np.mean(list(e88.kernel_dsm(lk, grid, w, W, S, xi).values()))
    pm = e109.measured_pm(grid, w, lk, S, None)
    assert e109.net_dsm(pm, W, xi) == pytest.approx(want, rel=1e-10)


def test_measured_pm_without_noise_is_grid_bp():
    grid, w = make_grid(8.0, 201)
    lk = LaplaceAR1(0.85).log_transition_matrix(grid)
    X = np.random.default_rng(7).standard_normal((5, 10))
    got = e109.measured_pm(grid, w, lk, np.zeros(5), None)(X, 0.4)
    al, de = np.exp(-0.4), 1 - np.exp(-0.8)
    assert np.allclose(got, grid_bp_batch(grid, w, lk, X, al, de)[0], atol=1e-12)
