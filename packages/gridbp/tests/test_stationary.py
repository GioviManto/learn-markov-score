import numpy as np
import torch

from gridbp import em, grids


def kernel(g, w, drift, sd):
    lk = -0.5 * (g[:, None] - drift(g)[None]) ** 2 / sd ** 2
    return torch.tensor(lk - np.log(np.exp(lk).T @ w)[None])


def test_a_chain_that_almost_never_changes_well_has_its_exact_law_at_once():
    G = grids.uniform(2.5, 121)
    g, w = G.points, G.weights
    lk = kernel(g, w, lambda a: a + 0.25 * (a - a ** 3) + 0.002, 0.13)                # two wells, a small push to the right
    A = np.exp(lk.numpy()) * w[None]
    lam = np.sort(np.abs(np.linalg.eigvals(A)))[::-1]
    assert 0 < 1 - lam[1] < 1e-3                                                      # 64 power steps move almost nothing
    B = np.vstack([np.eye(121) - A, w[None]])
    exact = np.linalg.lstsq(B, np.append(np.zeros(121), 1.0), rcond=None)[0]
    laws = em.Laws([True, False], torch.tensor(np.stack([g, g])), torch.tensor(np.stack([w, w])))
    got = laws(torch.stack([lk, lk]))
    np.testing.assert_allclose(np.exp(got[0].numpy()), exact, atol=1e-9)
    np.testing.assert_allclose(got[1].numpy(), -0.5 * g ** 2 - 0.5 * np.log(2 * np.pi))


def test_the_tails_are_positive_and_right():
    G = grids.uniform(8.0, 161)
    lk = kernel(G.points, G.weights, lambda a: 0.8 * a, 0.6)                          # stationary law: standard normal
    got = em.Laws([True], torch.tensor(G.points)[None], torch.tensor(G.weights)[None])(lk[None])[0].numpy()
    inside = np.abs(G.points) < 7                                                     # density down to 1e-11, relative error
    np.testing.assert_allclose(got[inside], (-0.5 * G.points ** 2 - 0.5 * np.log(2 * np.pi))[inside], atol=1e-3)
    assert np.isfinite(got).all()
