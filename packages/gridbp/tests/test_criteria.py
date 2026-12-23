"""Three ways to compare kernels on held-out noisy sequences, from the same fits: the evidence of the sequences as they are, the
denoising loss after noising them once more, and the evidence of those noisier copies."""
import numpy as np
import pytest
import torch

from gridbp import auto, em, grids
from gridbp.checkpoint import Checkpoint

CPU = dict(device="cpu", budget=2 ** 28)
SMALL = dict(candidates=("mixture1", "energy4"), ladder=(5, 10, 20, 40, 80), folds=3, grid=grids.uniform(5.0, 41), seed=3, **CPU)


def chain(n, seed=0, rho=0.85, L=12, noise=0.3):
    rng = np.random.default_rng(seed)
    a = np.empty((n, L))
    a[:, 0] = rng.standard_normal(n)
    for i in range(1, L):
        a[:, i] = rho * a[:, i - 1] + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
    return np.sqrt(1 - noise) * a + np.sqrt(noise) * rng.standard_normal((n, L)), np.full(n, np.sqrt(1 - noise)), np.full(n, noise)


def gaussian_kernel(rho, G):
    g = torch.as_tensor(G.points)
    v = 1 - rho ** 2
    return (-0.5 * (g[:, None] - rho * g[None]) ** 2 / v - 0.5 * np.log(2 * np.pi * v))[None]


def test_noisier_copies_have_the_law_they_claim():
    X, al, de = chain(4000, noise=0.4)
    s = auto._held_out_set(X, al, de, [(0.8, 0.36), (0.3, 0.91)], np.random.default_rng(1).standard_normal((2, *X.shape)))
    assert len(s.Y) == 3 * len(X) and np.array_equal(s.Y[: len(X)], X) and np.array_equal(s.var[: len(X)], de)
    for j, (a, d) in enumerate([(0.8, 0.36), (0.3, 0.91)], start=1):
        on = s.level == j
        assert np.allclose(s.alpha[on], a) and np.allclose(s.delta[on], d)
        assert np.allclose(s.var[on], a ** 2 * 0.4 / 0.6 + d)                            # the old noise, rescaled, plus the new one
        assert abs((s.Y[on] ** 2).mean() - (a ** 2 + s.var[on][0])) < 0.05               # unit-variance chain


@pytest.mark.parametrize("name", auto.CRITERIA)
def test_the_true_kernel_scores_best(name):
    X, al, de = chain(600)
    eps = np.random.default_rng(1).standard_normal((3, *X.shape))
    s, G = auto._held_out_set(X, al, de, [(0.95, 0.0975), (0.8, 0.36), (0.4, 0.84)], eps), grids.uniform(6.0, 121)
    g, w = (torch.as_tensor(x[None]) for x in (G.points, G.weights))
    law = -0.5 * g ** 2 - 0.5 * np.log(2 * np.pi)
    value = {r: float(auto.CRITERIA[name](em.score(gaussian_kernel(r, G), g, w, law, [s], 2 ** 28))[0]) for r in (0.7, 0.85, 0.95)}
    assert max(value, key=value.get) == 0.85


def test_watching_more_criteria_does_not_change_the_answer():
    X, al, de = chain(40)
    alone = auto.fit_auto(X, al, de, **SMALL)
    among = auto.fit_auto(X, al, de, watch=tuple(auto.CRITERIA), **SMALL)
    assert alone.report["chosen"]["family"] == among.report["chosen"]["family"] and alone.report["chosen"]["em_steps"] == among.report["chosen"]["em_steps"]
    assert all(torch.equal(alone.params[k], among.params[k]) for k in alone.params)


def test_criteria_share_their_fits(monkeypatch):
    X, al, de = chain(40)
    keep, watch = Checkpoint(None), tuple(auto.CRITERIA)
    first = auto.fit_auto(X, al, de, watch=watch, checkpoint=keep, **SMALL)
    monkeypatch.setattr(em, "fit", lambda *a, **k: pytest.fail("fitted again"))
    for c in watch:
        m = auto.fit_auto(X, al, de, watch=watch, criterion=c, checkpoint=keep, **SMALL)
        assert m.report["criterion"] == c and np.isfinite(m.report["chosen"]["score"])
    assert first.report["criterion"] == "evidence"


def test_a_criterion_must_be_watched_and_known():
    X, al, de = chain(20)
    with pytest.raises(ValueError, match="criterion"):
        auto.fit_auto(X, al, de, criterion="magic", **SMALL)
    with pytest.raises(ValueError, match="watch"):
        auto.fit_auto(X, al, de, criterion="denoising", watch=("evidence",), **SMALL)


def test_best_rung_ignores_what_comes_after_its_own_stop():
    assert auto._best_rung(np.array([0.0, 1.0, 0.5, 0.4, 0.3, 9.0]), patience=3) == 1
    assert auto._best_rung(np.array([0.0, 1.0, 0.5, 2.0, 0.3]), patience=3) == 3
    assert auto._best_rung(np.array([-np.inf, -np.inf, 0.0]), patience=3) == 2
