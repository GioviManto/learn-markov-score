"""markov_score.sliding: windowed inference for fixed-size denoisers and the transformer bias diagnostics (E119)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from markov_score import nn_torch as nt
from markov_score import sliding as sl
from markov_score import unet_ddpm as ud


def _pm(model):
    return lambda X, t: ud.posterior_mean(model, X, t)


def test_window_starts_cover_the_sequence():
    assert sl.window_starts(32, 32, 16).tolist() == [0]
    assert sl.window_starts(128, 32, 16).tolist() == [0, 16, 32, 48, 64, 80, 96]
    assert sl.window_starts(100, 32, 16).tolist() == [0, 16, 32, 48, 64, 68]
    with pytest.raises(ValueError):
        sl.window_starts(16, 32, 16)


@pytest.mark.parametrize("mode", ["centre", "average"])
def test_identity_at_the_training_length(mode):
    torch.manual_seed(0)
    m = nt.build("transformer", 32, d=32, heads=4, layers=2)
    X = np.random.default_rng(1).standard_normal((5, 32))
    assert np.array_equal(sl.slide_pm(_pm(m), 32, mode)(X, 0.3), _pm(m)(X, 0.3))


def test_centre_mode_takes_the_middle_half_of_each_window():
    """A fake denoiser that returns, at every site, the index of the window it came from (its first input value)."""
    L, d = 128, 32
    X = np.tile(np.arange(L, dtype=float), (2, 1))

    def tag(Xw, t):
        return np.repeat(Xw[:, :1], d, axis=1)                      # every site = the window's start
    out = sl.slide_pm(tag, d, "centre")(X, 0.1)
    expect = np.empty(L)
    for i in range(L):
        expect[i] = min(max(0, (i - 8) // 16 * 16), L - d) if i >= 24 else 0
    expect[L - 24:] = L - d                                          # the last window keeps its outer quarter
    assert np.array_equal(out[0], expect)


def test_average_mode_averages_the_covering_windows():
    L, d = 64, 32
    X = np.zeros((1, L))
    counter = {"w": 0}

    def ones(Xw, t):
        return np.ones_like(Xw) * np.arange(len(Xw))[:, None]       # window w returns w everywhere
    out = sl.slide_pm(ones, d, "average", stride=16)(X, 0.1)        # windows 0, 16, 32 -> values 0, 1, 2
    assert np.allclose(out[0, :16], 0.0) and np.allclose(out[0, 16:32], 0.5)
    assert np.allclose(out[0, 32:48], 1.5) and np.allclose(out[0, 48:], 2.0)
    del counter


def test_sliding_a_local_network_changes_nothing():
    """The window CNN (radius 4) sees the same inputs inside every kept region: sliding equals running it directly."""
    torch.manual_seed(0)
    m = nt.build("window", 32, radius=4, width=16)
    X = np.random.default_rng(2).standard_normal((3, 256))
    direct = _pm(m)(X, 0.2)
    for mode in ("centre", "average"):
        slid = sl.slide_pm(_pm(m), 32, mode)(X, 0.2)
        if mode == "centre":
            assert np.max(np.abs(slid - direct)) < 1e-5
        else:                                                         # window edges see zero padding: not identical
            assert np.max(np.abs(slid[:, 4:-4] - direct[:, 4:-4])) < 1.0


def test_vector_states_slide():
    torch.manual_seed(0)
    m = nt.Transformer(d=32, heads=4, layers=2, ch=2, pos="rel")
    X = np.random.default_rng(3).standard_normal((2, 96, 2))
    out = sl.slide_pm(_pm(m), 32, "centre")(X, 0.5)
    assert out.shape == X.shape
    assert np.allclose(out[:, :24], _pm(m)(X[:, :32], 0.5)[:, :24], atol=1e-6)


def test_untrained_far_bias_is_found_and_fixed():
    torch.manual_seed(0)
    m = nt.build("transformer", 32, d=32, heads=4, layers=2)
    with torch.no_grad():
        for a in sl._attention_layers(m):
            a.bias[:, 1:64] = torch.randn(4, 63)                       # trained distances -31 .. 31
    rep = sl.far_bias_report(m, 32)
    assert rep["far_bias_absmax"] == 0.0
    f = sl.with_far_bias_fixed(m, 32)
    for a, b in zip(sl._attention_layers(m), sl._attention_layers(f)):
        assert torch.equal(b.bias[:, 0], a.bias[:, 1]) and torch.equal(b.bias[:, 64], a.bias[:, 63])
        assert torch.equal(b.bias[:, 1:64], a.bias[:, 1:64])
    assert sl._attention_layers(m)[0].bias[:, 0].abs().max() == 0.0      # the original is untouched
    X = np.random.default_rng(4).standard_normal((2, 32))
    assert np.array_equal(_pm(f)(X, 0.3), _pm(m)(X, 0.3))                 # nothing changes at the training length


def test_local_attention_is_exact_within_the_radius_and_masks_beyond():
    torch.manual_seed(0)
    m = nt.build("transformer", 32, d=32, heads=4, layers=2)
    loc = sl.with_local_attention(m, 31)
    X = np.random.default_rng(5).standard_normal((2, 32))
    assert np.array_equal(_pm(loc)(X, 0.3), _pm(m)(X, 0.3))               # L = 32: no pair is farther than 31
    Y = np.random.default_rng(6).standard_normal((1, 200))
    Y2 = Y.copy()
    Y2[0, 150:] += 5.0                                                     # far away from site 10 (two layers: 62)
    a, b = _pm(loc)(Y, 0.3), _pm(loc)(Y2, 0.3)
    assert np.max(np.abs(a[0, :80] - b[0, :80])) < 1e-6
    assert sl._attention_layers(m)[0].mask_radius is None
