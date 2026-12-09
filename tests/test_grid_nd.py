"""grid_nd (E106): grid BP against the exact Gaussian posterior, the white-noise identity, the fits, and the networks'
vector-state (ch > 1) paths."""

import math

import numpy as np
import pytest
import torch

from markov_score import grid_nd as gn


def _gauss_kernel(U, rhos):
    """Row-stochastic grid kernel of independent stationary AR(1)s with unit variance, and its stationary law."""
    rhos = np.asarray(rhos, float)
    mean = U * rhos[None]
    var = 1.0 - rhos ** 2
    logk = -(((U[None, :, :] - mean[:, None, :]) ** 2) / (2 * var[None, None])).sum(-1)
    logk -= np.log(np.exp(logk - logk.max(1, keepdims=True)).sum(1, keepdims=True)) + logk.max(1, keepdims=True)
    log_pi = -0.5 * (U ** 2).sum(1)
    return logk, log_pi - np.log(np.exp(log_pi).sum())


def _exact(X, t, rho, sigma2=0.0):
    """E[y | x] for a unit-variance AR(1) a, y = a + sigma eta, x = alpha y + sqrt(Delta) xi (one coordinate)."""
    L = X.shape[1]
    a, d = math.exp(-t), 1.0 - math.exp(-2 * t)
    C = rho ** np.abs(np.subtract.outer(np.arange(L), np.arange(L))) + sigma2 * np.eye(L)
    G = a * C @ np.linalg.inv(a * a * C + d * np.eye(L))
    return X @ G.T


def _chains(n, L, rho, rng):
    z = np.empty((n, L))
    z[:, 0] = rng.standard_normal(n)
    for k in range(1, L):
        z[:, k] = rho * z[:, k - 1] + math.sqrt(1 - rho ** 2) * rng.standard_normal(n)
    return z


@pytest.mark.parametrize("t", [0.05, 0.5, 2.0])
def test_1d_matches_exact_gaussian(t):
    rng = np.random.default_rng(0)
    U, _ = gn.product_grid(-8, 8, 401)
    logK, log_pi = _gauss_kernel(U, [0.85])
    A = _chains(16, 10, 0.85, rng)
    a, d = math.exp(-t), 1 - math.exp(-2 * t)
    X = a * A + math.sqrt(d) * rng.standard_normal(A.shape)
    got = gn.posterior_mean(X[:, :, None], t, U, logK, log_pi)[:, :, 0]
    assert np.max(np.abs(got - _exact(X, t, 0.85))) < 1e-4


@pytest.mark.parametrize("t", [0.05, 0.7])
def test_white_noise_identity(t):
    rng = np.random.default_rng(1)
    U, _ = gn.product_grid(-8, 8, 401)
    logK, log_pi = _gauss_kernel(U, [0.8])
    s2 = 0.2
    Y = _chains(16, 10, 0.8, rng) + math.sqrt(s2) * rng.standard_normal((16, 10))
    a, d = math.exp(-t), 1 - math.exp(-2 * t)
    X = a * Y + math.sqrt(d) * rng.standard_normal(Y.shape)
    got = gn.posterior_mean(X, t, U, logK, log_pi, sigma2=s2)[:, :, 0]
    assert np.max(np.abs(got - _exact(X, t, 0.8, s2))) < 1e-4


def test_2d_independent_coordinates():
    rng = np.random.default_rng(2)
    U, _ = gn.product_grid([-6, -6], [6, 6], 61)
    logK, log_pi = _gauss_kernel(U, [0.8, 0.5])
    t = 0.1
    A = np.stack([_chains(8, 8, 0.8, rng), _chains(8, 8, 0.5, rng)], -1)
    a, d = math.exp(-t), 1 - math.exp(-2 * t)
    X = a * A + math.sqrt(d) * rng.standard_normal(A.shape)
    got = gn.posterior_mean(X, t, U, logK, log_pi)
    assert np.max(np.abs(got[..., 0] - _exact(X[..., 0], t, 0.8))) < 1e-3
    assert np.max(np.abs(got[..., 1] - _exact(X[..., 1], t, 0.5))) < 1e-3


def test_stationary_law_of_gaussian_kernel():
    U, _ = gn.product_grid(-8, 8, 201)
    logK, log_pi = _gauss_kernel(U, [0.9])
    assert np.max(np.abs(np.exp(gn.stationary_log_pi(logK)) - np.exp(log_pi))) < 1e-6


def test_fit_clean_learns_the_conditional_mean():
    rng = np.random.default_rng(3)
    A = _chains(256, 16, 0.8, rng)[:, :, None]
    U, axes = gn.data_grid(A, 81)
    ker, saved = gn.fit_clean(A, U, gn.FitConfig(checkpoints=(100, 600), hidden=32, seed=0))
    assert set(saved) == {100, 600}
    K = np.exp(gn.log_matrix_of(ker, saved[600][0]))
    j = int(np.argmin(np.abs(U[:, 0] - 1.5)))
    assert abs(float(K[j] @ U[:, 0]) - 0.8 * U[j, 0]) < 0.25
    assert saved[600][1]["loss"] < saved[100][1]["loss"] + 0.05


def test_fit_noise_runs_and_returns_a_positive_sigma():
    rng = np.random.default_rng(4)
    Y = _chains(64, 8, 0.8, rng) + 0.4 * rng.standard_normal((64, 8))
    U, axes = gn.data_grid(Y[:, :, None], 61)
    log_pi = gn.soft_marginal(Y[:, :, None], U, axes)
    ker, saved = gn.fit_noise(Y[:, :, None], U, log_pi, gn.FitConfig(checkpoints=(5, 20), hidden=16, batch=16, seed=0))
    s2 = saved[20][1]["sigma2"]
    assert np.isfinite(s2) and s2 > 0
    assert np.all(np.isfinite(gn.log_matrix_of(ker, saved[20][0])))


def test_networks_take_vector_states():
    from markov_score import nn_torch as nt
    from markov_score import unet_ddpm as ud
    x2, x1, t = torch.randn(3, 32, 2), torch.randn(3, 32), torch.full((3,), 0.3)
    assert ud.UNetDDPM(base=16, ch=2)(x2, t).shape == (3, 32, 2)
    assert ud.UNetDDPM(base=16)(x1, t).shape == (3, 32)
    for pos in ("rel", "abs"):
        assert nt.Transformer(d=16, heads=4, ch=2, pos=pos)(x2, t).shape == (3, 32, 2)
        assert nt.Transformer(d=16, heads=4, pos=pos)(x1, t).shape == (3, 32)
        assert nt.Transformer(d=16, heads=4, ch=2, pos=pos)(torch.randn(2, 96, 2), t[:2]).shape == (2, 96, 2)
    A = np.random.default_rng(5).standard_normal((20, 32, 2))
    saved = ud.train_dsm(ud.UNetDDPM(base=16, ch=2), A, (0.1, 1.0),
                         ud.DSMConfig(steps=3, batch_size=4, warmup=1, checkpoints=(3,)))
    assert set(saved) == {3}
    saved = nt.train(nt.Transformer(d=16, heads=4, ch=2, pos="abs"), A,
                     nt.TrainConfig(steps=3, batch_size=4, checkpoints=(3,), t_levels=(0.1, 1.0)))
    assert set(saved) == {3}
