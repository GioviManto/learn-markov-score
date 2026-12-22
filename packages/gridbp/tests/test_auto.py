import numpy as np
import pytest
import torch

import gridbp
from gridbp import engine, grids


def chain(n, L, seed, rho=0.85):
    r = np.random.default_rng(seed)
    a = np.zeros((n, L)); a[:, 0] = r.standard_normal(n)
    for i in range(1, L):
        a[:, i] = rho * a[:, i - 1] + r.laplace(scale=np.sqrt((1 - rho ** 2) / 2), size=n)
    return a, r


@pytest.fixture(scope="module")
def model():
    a, r = chain(150, 12, 0)
    t = r.choice([0.05, 0.3, 1.0], 150)
    al, de = np.exp(-t), 1 - np.exp(-2 * t)
    X = al[:, None] * a + np.sqrt(de)[:, None] * r.standard_normal(a.shape)
    return gridbp.fit_auto(X, al, de, candidates=("mixture1", "mixture4", "energy8"), ladder=(10, 40, 80), device="cpu")


def test_it_denoises_nearly_as_well_as_the_true_kernel(model):
    a, r = chain(200, 12, 1)
    al, de = np.exp(-0.3), 1 - np.exp(-0.6)
    Y = al * a + np.sqrt(de) * r.standard_normal(a.shape)
    G = grids.uniform(8.0, 401)
    b = np.sqrt((1 - 0.85 ** 2) / 2)
    lk = -np.abs(G.points[:, None] - 0.85 * G.points[None]) / b - np.log(2 * b)
    best = engine.posterior_mean(torch.tensor(lk)[None], torch.tensor(G.points), torch.tensor(G.weights), torch.tensor(Y)[None], al, de)[0].numpy()
    mse = lambda m: float(((m - a) ** 2).mean())  # noqa: E731
    assert mse(model.denoise(Y, al, de)) < 1.05 * mse(best) < 0.9 * mse(Y / al)
    np.testing.assert_allclose(model.score(Y, al, de), (al * model.denoise(Y, al, de) - Y) / de)


def test_local_and_global_agree_and_small_noise_switches_to_local(model):
    a, r = chain(8, 12, 2)
    for t, tol in ((0.05, 2e-3), (1e-3, 2e-3)):
        al, de = np.exp(-t), 1 - np.exp(-2 * t)
        Y = al * a + np.sqrt(de) * r.standard_normal(a.shape)
        d = (model.denoise(Y, al, de, method="local") - model.denoise(Y, al, de, method="global")) * al / np.sqrt(de)
        assert np.sqrt(np.mean(d ** 2)) < tol
    assert model._global_grid(np.array([2e-6]), np.array([1.0])).n > 2 * model.grid.n - 1


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        gridbp.fit_auto(np.full((10, 5), np.nan), 1.0, 0.1)
    with pytest.raises(ValueError):
        gridbp.fit_auto(np.zeros((10, 5)), 1.0, 0.0)
