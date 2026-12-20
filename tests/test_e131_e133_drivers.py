"""Unit tests for the new pieces of E131-E133: the linear filter, the sampler start, the exact Gaussian targets."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "src")]

torch = pytest.importorskip("torch")


def test_linear_filter_is_a_convolution_with_interpolated_weights():
    import e132_linear_correction as e
    m = e.linear_correction(radius=2, levels=(0.1, 1.0))
    with torch.no_grad():
        m.w[0] = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0])          # identity at t = 0.1
        m.w[1] = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0])          # x_{k-1} at t = 1
    x = torch.arange(1.0, 7.0)[None, :]
    lo = m(x, x, torch.tensor([0.1]))
    hi = m(x, x, torch.tensor([1.0]))
    mid = m(x, x, torch.tensor([np.sqrt(0.1)]))                   # halfway in log t
    assert torch.allclose(lo, x)
    assert torch.allclose(hi, torch.tensor([[0.0, 1, 2, 3, 4, 5]]))   # zero padding at the left end
    assert torch.allclose(mid, 0.5 * (lo + hi), atol=1e-5)
    assert torch.allclose(m(x, x, torch.tensor([50.0])), hi)       # held constant above the top level


def test_zero_filter_leaves_the_kernel_unchanged():
    import e132_linear_correction as e
    m = e.linear_correction(radius=31)
    x = torch.randn(3, 32)
    assert torch.count_nonzero(m(x, x, torch.full((3,), 0.3))) == 0


def test_exact_targets_at_white_noise_and_known_rho():
    import e133_fit_targets as e
    S = e.e83.fgn_cov(0.5)
    rho, s, _ = e.diffusion_target(S, 0.05, 0.9)
    assert abs(rho) < 1e-4 and abs(s - 1.0) < 1e-4
    assert e.floor(S, e.chain_cov(0.0, 1.0)) < 1e-8
    C = e.chain_cov(0.5, np.sqrt(0.75))                            # stationary from site 1
    assert np.allclose(np.diag(C), 1.0) and abs(C[0, 3] - 0.125) < 1e-12


def test_generate_from_matches_generate_with_the_same_start():
    import e109_generation_paper as e109
    import e131_calcium_sampler as e

    def pm(X, t):
        return 0.5 * X

    lad = np.geomspace(3.0, 0.01, 6)
    r1, r2 = np.random.default_rng(0), np.random.default_rng(0)
    a = e109.generate(pm, (2, 5), lad, r1)
    x0 = r2.standard_normal((2, 5))
    b = e.generate_from(pm, x0, lad, r2)
    assert np.array_equal(a, b)
