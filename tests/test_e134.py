"""E134's new pieces: the occupied-column pair M-step equals the base M-step, the pair-chain sampler, the statistics."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import e134_turbulence as d  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402
from markov_score.neural_pair_kernel import NeuralPairEnergyKernel  # noqa: E402
from markov_score.pair_bp import stationary_pair  # noqa: E402


def _sparse_triples(G, seed=0):
    rng = np.random.default_rng(seed)
    xi3 = rng.random((G, G, G)) * (rng.random((1, G, G)) < 0.3)       # about 70% of the columns empty
    return xi3


def test_occupied_m_step_equals_base():
    grid, w = make_grid(4.0, 13)
    xi3 = _sparse_triples(13)
    base = NeuralPairEnergyKernel.init(hidden=6, seed=3, half_width=4.0, lr=1e-2, n_inner=5)
    occ = d.occupied_pair_kernel().init(hidden=6, seed=3, half_width=4.0, lr=1e-2, n_inner=5)
    assert np.allclose(base.theta, occ.theta)
    for _ in range(3):
        base, occ = base.m_step(xi3, grid, w), occ.m_step(xi3, grid, w)
        assert base.accepted == occ.accepted
        # the last entry is the output bias: a constant energy shift cancels in the normalisation, so its gradient is
        # zero up to round-off, which Adam's normalisation amplifies (~1e-10); the kernel does not depend on it
        assert np.allclose(base.theta[:-1], occ.theta[:-1], rtol=1e-7, atol=1e-10)
        assert abs(base.theta[-1] - occ.theta[-1]) < 1e-8
        assert abs(base.q(xi3, grid, w) - occ.q(xi3, grid, w)) < 1e-10
        assert np.allclose(base.log_k2(grid, w), occ.log_k2(grid, w), rtol=1e-9, atol=1e-9)


def test_pair_chain_first_order_kernel():
    """A pair kernel that ignores a_{t-2} (Gaussian AR(1), rho 0.8): the chain has unit variance and lag-1 corr 0.8."""
    grid, w = make_grid(6.0, 121)
    k, j = np.meshgrid(grid, grid, indexing="ij")
    lk1 = -0.5 * (k - 0.8 * j) ** 2 / 0.36
    lk1 -= np.log((np.exp(lk1) * w[:, None]).sum(axis=0, keepdims=True))
    lk2 = np.repeat(lk1[:, :, None], len(grid), axis=2)
    mu2 = stationary_pair(lk2, w)
    Y = d.sample_pair_chain(lk2, mu2, grid, w, 4000, 40, np.random.default_rng(0))
    assert abs(Y.var() - 1.0) < 0.05
    c1 = np.mean(Y[:, 1:] * Y[:, :-1]) / Y.var()
    assert abs(c1 - 0.8) < 0.02


def test_stats_on_white_noise():
    cfg = dict(d.SETTINGS)
    Y = np.random.default_rng(1).standard_normal((2000, 200))
    st = d.stats(cfg, Y, 10)
    F4 = np.array(st["F4"].split(";"), float)
    S2 = np.array(st["S2"].split(";"), float)
    assert np.all(np.abs(F4 - 3) < 0.1) and np.all(np.abs(S2 - 2) < 0.05)
    assert abs(float(st["acf_v"].split(";")[0])) < 0.02
