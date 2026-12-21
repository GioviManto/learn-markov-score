"""Unit tests for the E137 driver's pieces (no cluster output needed)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "src")]

import e83_fgn as e83  # noqa: E402
import e133_fit_targets as e133  # noqa: E402
import e136_least_squares_correction as e136  # noqa: E402
import e137_global_correctors as e137  # noqa: E402


def _data(seed=0, n=3000, L=32):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, L))
    eps = 0.9 * X + 0.1 * rng.standard_normal((n, L))
    return X, eps


def test_free_filter_is_e136s_exactly():
    X, eps = _data()
    G, b = e137.filter_normal_equations(X, eps, 0.7, 31)
    assert np.array_equal(np.linalg.solve(G, b), e136.fit_filter_exact_z(X, eps, 0.7, 31))


@pytest.mark.parametrize("r", e137.RADII)
def test_radius_filter_is_the_smaller_free_filter(r):
    X, eps = _data(1)
    G, b = e137.filter_normal_equations(X, eps, 0.5, 31)
    w = e137.radius_filter(G, b, r)
    assert np.allclose(w[31 - r:31 + r + 1], e136.fit_filter_exact_z(X, eps, 0.5, r), atol=1e-10)
    assert not w[:31 - r].any() and not w[32 + r:].any()


def test_tail_taps_rows():
    T = e137.tail_taps("power", 1.2)
    J = np.arange(-31, 32)
    assert T.shape == (3, 63) and T[0, 31] == 1 and T[1, 30] == T[1, 32] == 1
    assert T[2, 33] == pytest.approx(2 ** -1.2) and T[2, 31] == T[2, 30] == 0
    assert np.allclose(e137.tail_taps("gauss", 3.0)[2, np.abs(J) >= 2], np.exp(-J[np.abs(J) >= 2] ** 2 / 18.0))


@pytest.mark.parametrize("shape,p,grid", [("power", 1.3, e137.BETAS), ("gauss", 4.0, e137.ELLS)])
def test_shape_filter_recovers_a_shape_on_its_grid(shape, p, grid):
    X, _ = _data(2)
    w_true = np.array([0.05, -0.02, 0.01]) @ e137.tail_taps(shape, p)
    Y = e136.apply_filter(X, w_true)
    G, b = e137.filter_normal_equations(X, -Y, 0.0, 31)            # plain least squares for Y
    w, q = e137.shape_filter(G, b, shape, grid)
    assert q == p and np.allclose(w, w_true, atol=1e-10)


def test_products_and_their_derivatives():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((5, 32))
    phi, dphi = e137.products(X)
    ms = e137.MONOMIALS
    assert len(ms) == 50
    i = ms.index((-1, 0, 1))
    assert np.allclose(phi[:, 10, i], X[:, 9] * X[:, 10] * X[:, 11]) and np.allclose(dphi[:, 10, i], X[:, 9] * X[:, 11])
    i = ms.index((0, 0, 2))
    assert np.allclose(dphi[:, 4, i], 2 * X[:, 4] * X[:, 6])
    i = ms.index((-2, -1))
    assert not phi[:, 0, i].any() and not dphi[:, 5, i].any()      # zero outside the window; no x_k in it


def test_stein_term_matches_monte_carlo():
    """E[z_k phi(x)] = sqrt(Delta) E[d phi / d x_k] for x = alpha a + sqrt(Delta) z."""
    rng = np.random.default_rng(4)
    N, L, al, de = 400_000, 6, 0.8, 0.36
    A = rng.standard_normal((N, L)) @ np.linalg.cholesky(e83.fgn_cov(0.7)[:L, :L]).T
    Z = rng.standard_normal((N, L))
    X = al * A + np.sqrt(de) * Z
    phi, dphi = e137.products(X)
    k = 3
    mc = (Z[:, k, None] * phi[:, k, :]).mean(0)
    st = np.sqrt(de) * dphi[:, k, :].mean(0)
    assert np.max(np.abs(mc - st)) < 0.03


def test_fit_poly_recovers_a_cubic_and_a_filter():
    X, _ = _data(5, n=4000)
    w_true = np.zeros(63); w_true[30:33] = (0.1, 0.3, 0.1)
    phi, _ = e137.products(X)
    i = e137.MONOMIALS.index((0, 0, 0))
    Y = e136.apply_filter(X, w_true) + 0.05 * phi[:, :, i]
    v = e137.fit_poly(X, -Y, 0.0)                                   # plain least squares for Y
    assert np.allclose(v[:63], w_true, atol=1e-10) and v[63 + i] == pytest.approx(0.05)
    assert np.allclose(e137.apply_poly(X, v), Y, atol=1e-10)


def test_exact_floors_ordering_and_e136_identity():
    S = e83.fgn_cov(0.4)
    P = e133.chain_cov(S[0, 1], np.sqrt(1 - S[0, 1] ** 2))
    f = e137.exact_floors(S, P)
    assert f["floor_filter"] == pytest.approx(e136.corrected_floor(S, P, "filter", 31), abs=1e-12)
    assert f["floor_kernel"] == pytest.approx(e133.floor(S, P), rel=1e-12)
    rs = [f["floor_kernel"]] + [f[f"floor_r{r}"] for r in e137.RADII] + [f["floor_filter"]]
    assert all(a >= b - 1e-12 for a, b in zip(rs, rs[1:]))
    assert f["floor_filter"] - 1e-12 <= f["floor_power"] < f["floor_gauss"] < f["floor_kernel"]
    S5 = e83.fgn_cov(0.5)
    assert max(e137.exact_floors(S5, e133.chain_cov(0.0, 1.0, 32)).values()) < 1e-8


def test_one_bp_risks_equal_e136_risk_per_arm():
    """risks() runs BP once per level; every arm must equal e136.risk with the arm's own posterior mean, exactly."""
    from markov_score.bp_grid import make_grid
    from markov_score.priors import GaussianAR1
    grid, w = make_grid(7.0, 121)
    lk = GaussianAR1(0.2).log_transition_matrix(grid)
    cfg = dict(n_val=8, n_test=16)
    test = e83.bundle(cfg, "test", 0.6, 0)
    rng = np.random.default_rng(6)
    coefs = {a: 1e-3 * rng.standard_normal((12, 63)) for a in e137.ARMS if a not in ("kernel", "poly")}
    coefs["poly"] = 1e-3 * rng.standard_normal((12, 113))
    got = e137.risks(grid, w, lk, coefs, test)
    for a in e137.ARMS:
        assert got[a] == e136.risk(e137.corrected_pm(grid, w, lk, a, coefs.get(a)), test)
