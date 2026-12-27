"""Known answers of the autocorrelation correction (E155, gate G3)."""
import numpy as np
import pytest

from markov_score import autocorr_correction as ac
from markov_score.bp_grid import grid_bp_batch, make_grid
from markov_score.noising import alpha_delta

D = 32


def ar1(grid, rho, m=0.0):
    v = 1.0 - rho**2
    return -0.5 * (grid[:, None] - m - rho * (grid[None, :] - m)) ** 2 / v - 0.5 * np.log(2 * np.pi * v)


def toeplitz(c):
    i = np.arange(len(c))
    return np.asarray(c)[np.abs(i[:, None] - i[None])]


def fgn(H):
    r = np.arange(D, dtype=float)
    return toeplitz(0.5 * ((r + 1) ** (2 * H) - 2 * r ** (2 * H) + np.abs(r - 1) ** (2 * H)))


def test_chain_moments_of_a_gaussian_chain():
    g, w = make_grid(8.0, 401)
    m, C = ac.chain_moments(g, w, ar1(g, 0.6), None, D)
    assert np.abs(m).max() < 1e-10
    assert np.allclose(C, toeplitz(0.6 ** np.arange(D)), atol=1e-8)


def test_chain_moments_follow_a_moving_mean():
    g, w = make_grid(8.0, 401)                                        # starts at mean 0, relaxes to 0.5 with rate rho
    m, C = ac.chain_moments(g, w, ar1(g, 0.6, 0.5), None, D)
    assert np.allclose(m, 0.5 * (1 - 0.6 ** np.arange(D)), atol=1e-8)
    assert np.allclose(np.diag(C), 1.0, atol=1e-8)


@pytest.mark.parametrize("H", [0.4, 0.6])
@pytest.mark.parametrize("t", [0.05, 0.3, 2.0])
def test_gaussian_chain_plus_exact_gap_is_exact(H, t):
    g, w = make_grid(8.0, 401)
    S = fgn(H)
    lk = ar1(g, S[0, 1])
    m, C = ac.chain_moments(g, w, lk, None, D)
    al, de = alpha_delta(t)
    X = np.random.default_rng(0).multivariate_normal(np.zeros(D), al * al * S + de * np.eye(D), 50)
    bp = (X - al * grid_bp_batch(g, w, lk, X, al, de)[0]) / np.sqrt(de)
    exact = np.sqrt(de) * np.linalg.solve(al * al * S + de * np.eye(D), X.T).T
    assert np.abs(bp - exact).max() > 5e-3                             # without the correction it is wrong
    assert np.allclose(bp + ac.correction(X, t, m, C, S - C), exact, atol=1e-4)


def test_measurement_noise_is_part_of_the_model():
    g, w = make_grid(8.0, 401)                                        # y = a + s z with the right chain: gap 0 at every distance
    lk, s = ar1(g, 0.7), 0.4
    m, C = ac.chain_moments(g, w, lk, None, D)
    rng = np.random.default_rng(1)
    A = rng.multivariate_normal(np.zeros(D), C, 20000) + s * rng.standard_normal((20000, D))
    assert np.abs(ac.binned_gap(A, m, C, s * s)).max() < 0.02
    assert ac.binned_gap(A, m, C, 0.0)[0] == pytest.approx(s * s, abs=0.02)


def test_the_gap_is_recovered_and_the_reach_cuts_it():
    S = fgn(0.7)
    C = toeplitz(S[0, 1] ** np.arange(D))
    A = np.random.default_rng(2).multivariate_normal(np.zeros(D), S, 40000)
    g = ac.binned_gap(A, np.zeros(D), C)
    want = [np.concatenate([np.diagonal(S - C, r) for r in range(lo, min(hi, D - 1) + 1)]).mean() for lo, hi in ac.BINS]
    assert np.allclose(g, want, atol=0.02)
    assert not ac.gap_matrix(g, D, 0).any()
    G = ac.gap_matrix(g, D, 3)
    assert G[0, 2] == g[2] and G[0, 3] == 0.0 and np.allclose(G, G.T)
    assert ac.gap_matrix(g, D)[0, D - 1] == g[-1]


def test_reach_zero_adds_nothing_and_rows_keep_their_own_noise():
    C, G = np.eye(D), ac.gap_matrix(np.array([0, 0.1, 0.05, 0, 0, 0, 0.0]), D)
    X = np.random.default_rng(3).standard_normal((6, D))
    assert not ac.correction(X, 0.3, np.zeros(D), C, np.zeros((D, D))).any()
    S = np.array([0, 0, 0.5, 0.5, 0, 0.5])
    r = ac.correction(X, 0.3, np.zeros(D), C, G, S)
    for i, s in enumerate(S):
        assert np.allclose(r[i], ac.correction(X[i:i + 1], 0.3, np.zeros(D), C, G, s)[0])


def test_an_impossible_gap_does_not_blow_up():
    G = ac.gap_matrix(np.array([-1.5, 0, 0, 0, 0, 0, 0.0]), D)
    M = ac.correction_matrix(np.eye(D), G, 0.0, 0.05)
    assert np.isfinite(M).all() and np.linalg.eigvalsh(M).max() <= 1.0 / np.sqrt(alpha_delta(0.05)[1]) + 1e-9
