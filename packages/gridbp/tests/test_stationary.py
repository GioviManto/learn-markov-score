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
    np.testing.assert_allclose(np.exp(got[0].numpy()), exact, atol=1e-5)
    np.testing.assert_allclose(got[1].numpy(), -0.5 * g ** 2 - 0.5 * np.log(2 * np.pi))


def test_the_tails_are_positive_and_right():
    G = grids.uniform(8.0, 161)
    lk = kernel(G.points, G.weights, lambda a: 0.8 * a, 0.6)                          # stationary law: standard normal
    got = em.Laws([True], torch.tensor(G.points)[None], torch.tensor(G.weights)[None])(lk[None])[0].numpy()
    inside = np.abs(G.points) < 7                                                     # density down to 1e-11, relative error
    np.testing.assert_allclose(got[inside], (-0.5 * G.points ** 2 - 0.5 * np.log(2 * np.pi))[inside], atol=1e-3)
    assert np.isfinite(got).all()


def test_kernels_that_lose_mass_split_the_line_or_are_broken():
    """Seen in E139: a mixture fitted on a coarse grid collapses to spikes one coarse spacing apart. On a finer grid its columns do not
    sum to one, and it never leaves the points it can reach. The law is then the one reached from the standard normal."""
    G = grids.uniform(8.0, 401)
    g, w = G.points, G.weights
    spikes = -0.5 * ((g[:, None] - g[None]) / 0.001) ** 2 - np.log(0.001 * np.sqrt(2 * np.pi))                     # stays where it is
    for jump, p in ((0.16, 0.1), (-0.16, 0.12)):
        spikes = np.logaddexp(spikes, np.log(p) - 0.5 * ((g[:, None] - g[None] - jump) / 0.001) ** 2 - np.log(0.001 * np.sqrt(2 * np.pi)))
    lk = torch.tensor(np.stack([spikes, np.full((401, 401), np.nan), kernel(g, w, lambda a: 0.8 * a, 0.6).numpy() + 0.7]))
    got = em.Laws([True] * 3, torch.tensor(np.tile(g, (3, 1))), torch.tensor(np.tile(w, (3, 1))))(lk).numpy()
    K = np.exp(spikes) * w[:, None]
    K, m = K / K.sum(0), np.exp(-0.5 * g ** 2) * w
    P = np.linalg.matrix_power(K, 2 ** 24)
    np.testing.assert_allclose(np.exp(got[0]) * w, P @ (m / m.sum()), atol=1e-5)
    inside = np.abs(g) < 6
    np.testing.assert_allclose(got[2][inside], (-0.5 * g ** 2 - 0.5 * np.log(2 * np.pi))[inside], atol=1e-3)        # a constant factor is no matter
