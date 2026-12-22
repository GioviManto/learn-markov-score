"""Three-lag-state BP (markov_score.triple_bp, E107 part B): it IS pair-state BP when the kernel ignores a_{t-3}, it
returns the exact Gaussian posterior mean of a stationary Gaussian AR(3) (up to the grid), its stationary law is a fixed
point, and the clean quadruple histogram keeps unit mass and first moments."""

from __future__ import annotations

import numpy as np

from markov_score.bp_grid import make_grid
from markov_score.pair_bp import pair_bp_batch, stationary_pair
from markov_score.triple_bp import clean_quadruples, stationary_triple, triple_bp_batch


def _norm_last(lk, w):
    return lk - np.log(np.sum(np.exp(lk) * w, axis=-1, keepdims=True))


def _ar3_cov(phi, L):
    """Autocorrelation of a stationary AR(3) from Yule-Walker, and its innovation variance for unit variance."""
    p1, p2, p3 = phi
    # r1 = p1 + p2 r1 + p3 r2,  r2 = p1 r1 + p2 + p3 r1,  r3 = p1 r2 + p2 r1 + p3
    A = np.array([[1.0 - p2, -p3, 0.0], [-(p1 + p3), 1.0, 0.0], [-p2, -p1, 1.0]])
    r1, r2, r3 = np.linalg.solve(A, np.array([p1, p2, p3]))
    rho = [1.0, r1, r2, r3]
    for _ in range(4, L):
        rho.append(p1 * rho[-1] + p2 * rho[-2] + p3 * rho[-3])
    rho = np.array(rho[:L])
    s2 = 1.0 - p1 * r1 - p2 * r2 - p3 * r3
    k = np.arange(L)
    return rho[np.abs(k[:, None] - k[None, :])], s2


def _gauss_k3(grid, w, phi, s2):
    i, j, k, l = np.meshgrid(grid, grid, grid, grid, indexing="ij")
    m = phi[0] * k + phi[1] * j + phi[2] * i
    return _norm_last(-0.5 * (l - m) ** 2 / s2, w)


def test_a_kernel_that_ignores_the_third_lag_is_pair_bp():
    grid, w = make_grid(5.0, 21)
    rng = np.random.default_rng(0)
    # an arbitrary non-Gaussian second-order kernel K2(l | k, j)
    lk2_nat = _norm_last(-0.5 * (grid[None, None, :] - 0.6 * grid[None, :, None] - 0.2 * grid[:, None, None]) ** 2 / 0.5
                         - 0.3 * np.abs(grid[None, None, :]), w)                     # [j, k, l]
    lk3 = np.broadcast_to(lk2_nat[None], (len(grid),) * 4).copy()                   # [i, j, k, l], no dependence on i
    lk2_pair = np.transpose(lk2_nat, (2, 1, 0))                                    # pair_bp's [l, k, j]
    mu2 = stationary_pair(lk2_pair, w)                                             # [k = a_t, j = a_{t-1}]
    log_mu3 = np.log(mu2.T)[:, :, None] + lk2_nat                                   # p(a_0 = j, a_1 = k, a_2 = l)
    X = rng.standard_normal((5, 9)) * 1.2
    for al, de in ((0.9, 0.19), (0.4, 0.84)):
        m2, v2 = pair_bp_batch(grid, w, lk2_pair, X, al, de, np.log(mu2))
        m3, v3 = triple_bp_batch(grid, w, lk3, X, al, de, log_mu3)
        np.testing.assert_allclose(m3, m2, atol=1e-10)
        np.testing.assert_allclose(v3, v2, atol=1e-10)
    m4, _ = triple_bp_batch(grid, w, lk3, X, 0.9, 0.19, log_mu3, chunk=2)          # chunking changes nothing
    np.testing.assert_allclose(m4, pair_bp_batch(grid, w, lk2_pair, X, 0.9, 0.19, np.log(mu2))[0], atol=1e-10)


def test_the_gaussian_ar3_posterior_mean_is_exact():
    grid, w = make_grid(6.0, 41)
    phi = (0.5, 0.2, 0.15)
    L = 8
    S, s2 = _ar3_cov(phi, L)
    lk3 = _gauss_k3(grid, w, phi, s2)
    mu3 = stationary_triple(lk3, w)
    rng = np.random.default_rng(1)
    A = rng.standard_normal((16, L)) @ np.linalg.cholesky(S).T
    for al, de in ((0.95, 0.0975), (0.6, 0.64)):
        X = al * A + np.sqrt(de) * rng.standard_normal(A.shape)
        exact = X @ (al * S @ np.linalg.inv(al ** 2 * S + de * np.eye(L))).T
        m, _ = triple_bp_batch(grid, w, lk3, X, al, de, np.log(mu3))
        assert np.max(np.abs(m - exact)) < 5e-3, np.max(np.abs(m - exact))


def test_the_stationary_triple_law_is_a_fixed_point_with_the_ar3_covariance():
    grid, w = make_grid(6.0, 41)
    phi = (0.5, 0.2, 0.15)
    S, s2 = _ar3_cov(phi, 3)
    lk3 = _gauss_k3(grid, w, phi, s2)
    mu = stationary_triple(lk3, w)
    www = w[:, None, None] * w[None, :, None] * w[None, None, :]
    assert abs(np.sum(mu * www) - 1.0) < 1e-12
    nxt = np.einsum("ijk,i,ijkl->jkl", mu, w, np.exp(lk3))
    np.testing.assert_allclose(nxt, mu, atol=1e-9 * mu.max())
    m = mu * www
    for a, b in ((0, 1), (0, 2), (1, 2)):
        ga = np.meshgrid(grid, grid, grid, indexing="ij")
        assert abs(np.sum(m * ga[a] * ga[b]) - S[a, b]) < 2e-3


def test_clean_quadruples_unit_mass_and_first_moments():
    grid, _ = make_grid(4.0, 17)
    rng = np.random.default_rng(2)
    A = rng.uniform(-3.5, 3.5, size=(6, 10))
    xi = clean_quadruples(grid, A)
    assert abs(xi.sum() - 6 * 7) < 1e-9
    for ax, s in zip(range(4), range(4)):
        other = tuple(a for a in range(4) if a != ax)
        assert abs(np.sum(xi.sum(axis=other) * grid) - A[:, s:10 - 3 + s].sum()) < 1e-9


def test_the_neural_triple_kernel_is_normalised_and_its_m_step_raises_q_without_mutating():
    from markov_score.neural_triple_kernel import NeuralTripleEnergyKernel

    grid, w = make_grid(4.0, 9)
    k0 = NeuralTripleEnergyKernel.init(hidden=8, seed=3, half_width=4.0)
    lk = k0.log_k3(grid, w)
    assert lk.shape == (9, 9, 9, 9)
    np.testing.assert_allclose(np.sum(np.exp(lk) * w, axis=-1), 1.0, atol=1e-12)
    rng = np.random.default_rng(4)
    A = np.zeros((40, 12))
    for t in range(1, 12):
        A[:, t] = 0.8 * A[:, t - 1] + 0.6 * rng.standard_normal(40)
    xi = clean_quadruples(grid, A)
    theta0 = k0.theta.copy()
    q0 = k0.q(xi, grid, w)
    k = k0
    for _ in range(5):
        k = k.m_step(xi, grid, w)
    assert k.q(xi, grid, w) > q0 + 1e-3
    np.testing.assert_array_equal(k0.theta, theta0)
