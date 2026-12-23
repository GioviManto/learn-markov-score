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
    assert model.grid_for(np.zeros((1, 12)), np.array([1.0]), np.array([2e-6])).n > 2 * model.grid.n


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        gridbp.fit_auto(np.full((10, 5), np.nan), 1.0, 0.1)
    with pytest.raises(ValueError):
        gridbp.fit_auto(np.zeros((10, 5)), 1.0, 0.0)


def test_every_choice_is_reported_and_small_samples_work(model):
    r = model.report
    assert r["chosen"]["cv_evidence"] == max(c["cv_evidence"] for c in r["candidates"]) and len(r["candidates"]) == 3
    assert all(v.shape[0] == 1 for v in model.params.values())
    a, rng = chain(6, 12, 3)
    m = gridbp.fit_auto(a + 0.3 * rng.standard_normal(a.shape), 1.0, 0.09, candidates=("mixture1",), ladder=(5, 10), device="cpu")
    assert np.isfinite(m.denoise(a, 1.0, 0.09)).all()


def test_a_fit_that_has_peaked_stops_early():
    from gridbp import em, families
    a, rng = chain(6, 12, 4)
    X = a + 0.3 * rng.standard_normal(a.shape)
    val = em.ScoreSet(X, np.ones(6), np.full(6, .09), np.full(6, .09), np.zeros_like(X), np.zeros(6, int))
    G = grids.uniform(6.0, 61)
    g, w = torch.tensor(G.points)[None], torch.tensor(G.weights)[None]
    f = em.fit(families.make("mixture1", 6.0), [em.Problem((0,), X, np.ones(6), np.full(6, .09), val, val, 0)], g, w, (1, 2, 3, 4, 5),
               stop=lambda val: len(val["ev"]) >= 2)
    assert f.ladder == [1, 2] and f.val_ev.shape == (2, 1) and len(f.saved) == 2


def test_the_denoising_grid_covers_values_the_training_set_never_reached(model):
    """A spike far outside the training range: the answer must be the one of a grid wide enough to hold it."""
    a, r = chain(4, 12, 5)
    a[0, 5:] += 2.5 * model.grid.half_width * 0.85 ** np.arange(7)
    al, de = np.exp(-0.05), 1 - np.exp(-0.1)
    Y = al * a + np.sqrt(de) * r.standard_normal(a.shape)
    wide = grids.uniform(5 * model.grid.half_width, 5 * (model.grid.n - 1) + 1)
    lk, g, w = model.log_kernel(wide)
    ref = engine.posterior_mean(lk, g, w, torch.tensor(Y)[None], al, de)[0].numpy()
    for method in ("global", "local"):
        assert np.abs(model.denoise(Y, al, de, method=method) - ref).max() < 0.02, method
    # noisy sequences point far away without meaning it: they must not widen the grid
    assert model.grid_for(30 * np.ones((1, 12)), np.array([0.05]), np.array([0.9975])).half_width == model.grid.half_width


def test_order_two_is_found_and_used():
    r = np.random.default_rng(6)
    a, b, L, n = 0.1, 0.75, 12, 120
    s = np.sqrt((1 - b ** 2) * (1 - (a / (1 - b)) ** 2))
    x = np.zeros((n + 100, L + 60))
    for i in range(2, L + 60):
        x[:, i] = a * x[:, i - 1] + b * x[:, i - 2] + s * r.standard_normal(n + 100)
    x = x[:, 60:]
    Y = x + 0.3 * r.standard_normal(x.shape)
    m = gridbp.fit_auto(Y[:n], 1.0, 0.09, candidates=("mixture1",), ladder=(5, 20), folds=2, grid=grids.uniform(5.0, 31), max_order=2, device="cpu")
    assert m.order == 2 and m.report["order"]["gain_per_site"] > 0
    second = m.denoise(Y[n:], 1.0, 0.09)
    m.second = None
    first = m.denoise(Y[n:], 1.0, 0.09)
    assert ((second - x[n:]) ** 2).mean() < 0.95 * ((first - x[n:]) ** 2).mean()
