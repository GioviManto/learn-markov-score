"""A mixture component narrower than the grid spacing is counted several times over by the quadrature. E139 and E141 chose such
kernels by held-out evidence on calcium: 2 nats per site too good, twice the denoising loss."""
import warnings

import numpy as np
import pytest
import torch

import gridbp
from gridbp import em, grids
from gridbp.families import Mixture, make


def flat_with_spikes(n, L, seed):
    """Long flat stretches and rare jumps: what tempts a component to collapse."""
    r = np.random.default_rng(seed)
    a = np.zeros((n, L))
    a[:, 0] = 0.3 * r.standard_normal(n)
    for i in range(1, L):
        a[:, i] = np.where(r.random(n) < 0.06, 2.5 + 0.3 * r.standard_normal(n), 0.98 * a[:, i - 1])
    return a + 0.3 * r.standard_normal(a.shape)


@pytest.mark.parametrize("name", ["mixture4", "tilt4x16"])
def test_no_component_is_narrower_than_the_spacing(name):
    G = grids.uniform(5.0, 101)
    g, w = torch.tensor(G.points)[None], torch.tensor(G.weights)[None]
    fam = make(name, 5.0)
    p = fam.init([0])
    p["s2" if "s2" in p else "logs2"] = torch.full((1, 4), 1e-6 if "s2" in p else np.log(1e-6), dtype=torch.float64)
    mass = (torch.exp(fam.log_k(p, g, g, w))[0] * w[0][:, None]).sum(0)[25:76]
    assert float((mass - 1).abs().max()) < 1e-6


def test_the_evidence_is_the_same_on_a_finer_grid():
    X, te = flat_with_spikes(60, 24, 0), flat_with_spikes(60, 24, 1)
    G, fine = grids.uniform(5.0, 51), grids.uniform(5.0, 401)
    val = em.ScoreSet(te, np.ones(60), np.full(60, 0.09), np.full(60, 0.09), np.zeros_like(te), np.zeros(60, int))
    prob = em.Problem(("x",), X, np.ones(60), np.full(60, 0.09), val, val, 0)
    t = lambda x: torch.tensor(x)[None]                                 # noqa: E731
    f = em.fit(Mixture(4), [prob], t(G.points), t(G.weights), (0, 200))
    p = f.params_at([1])
    assert float(p["s2"].min()) >= (10 / 50) ** 2 * (1 - 1e-12)
    g, w = t(fine.points), t(fine.weights)
    lk = Mixture(4).log_k(p, g, g, w)
    again = em.score(lk, g, w, em.Laws([False], g, w)(lk), [val], 2 ** 30)["ev"][0]
    assert abs(again - f.val_ev[1, 0]) < 1e-3


def test_an_unsettled_grid_is_reported():
    X = flat_with_spikes(30, 12, 0)
    kw = dict(candidates=("mixture2",), ladder=(10, 40), folds=2, device="cpu")
    with pytest.warns(UserWarning, match="grid"):
        m = gridbp.fit_auto(X, 1.0, 0.09, max_points=60, tol=1e-12, **kw)
    assert m.report["grid_settled"] is False
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = gridbp.fit_auto(X, 1.0, 0.09, tol=3e-2, **kw)
    assert m.report["grid_settled"] is True
