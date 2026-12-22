"""The batched torch E-step against the project's reference numpy E-step (markov_score.em)."""
import numpy as np
import pytest
import torch

from gridbp.engine import estep, estep_chunked, posterior_mean
from markov_score.bp_grid import grid_bp_batch, make_grid
from markov_score.em import e_step
from markov_score.kernels import MixtureInnovationKernel


def _kernels(grid):
    rng = np.random.default_rng(0)
    ks = [MixtureInnovationKernel.init(c, 0.7, 0.5, rng).log_transition_matrix(grid) for c in (1, 3, 8)]
    return ks


def _data(B, L, seed):
    rng = np.random.default_rng(seed)
    a = np.zeros((B, L))
    a[:, 0] = rng.standard_normal(B)
    for i in range(1, L):
        a[:, i] = 0.8 * a[:, i - 1] + 0.6 * rng.laplace(size=B) / np.sqrt(2)
    return a


@pytest.mark.parametrize("alpha,delta", [(0.95, 0.1), (0.5, 0.75), (0.999, 0.002)])
def test_single_fit_matches_reference(alpha, delta):
    grid, w = make_grid(8.0, 201)
    lk = _kernels(grid)[2]
    A = _data(37, 9, 1)
    X = alpha * A + np.sqrt(delta) * np.random.default_rng(2).standard_normal(A.shape)
    ref = e_step(grid, w, lk, X, alpha, delta)
    r = estep(torch.tensor(lk)[None], torch.tensor(grid), torch.tensor(w), torch.tensor(X)[None], alpha, delta)
    np.testing.assert_allclose(r.xi[0].numpy(), ref.xi, rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(r.site1[0].numpy(), ref.site1, rtol=1e-10, atol=1e-13)
    assert abs(float(r.log_ev[0]) - ref.log_evidence) <= 1e-9 * abs(ref.log_evidence)
    assert float(r.n_edges[0]) == ref.n_edges


def test_many_fits_equal_separate_calls_with_padding_and_mixed_levels():
    """Three fits with different kernels, grids, sizes and per-sequence noise levels, padded to one batch."""
    rng = np.random.default_rng(5)
    sizes, L, N = (11, 30, 4), 7, 151
    grids = [make_grid(hw, N) for hw in (6.0, 8.0, 10.0)]
    lks = [k for k in (_kernels(grids[0][0])[0], _kernels(grids[1][0])[1], _kernels(grids[2][0])[2])]
    levels = [(0.9, 0.19), (0.6, 0.64)]
    B = max(sizes)
    X = np.zeros((3, B, L))
    al = np.ones((3, B))
    de = np.ones((3, B))
    mask = np.zeros((3, B))
    refs = []
    for f, n in enumerate(sizes):
        lev = rng.integers(0, 2, n)
        A = _data(n, L, 10 + f)
        Xs = np.empty_like(A)
        tot = None
        for j, (a_, d_) in enumerate(levels):
            sel = lev == j
            Xs[sel] = a_ * A[sel] + np.sqrt(d_) * rng.standard_normal((sel.sum(), L))
            if sel.any():
                part = e_step(grids[f][0], grids[f][1], lks[f], Xs[sel], a_, d_)
                tot = part if tot is None else tot + part
        refs.append(tot)
        X[f, :n] = Xs
        al[f, :n] = [levels[j][0] for j in lev]
        de[f, :n] = [levels[j][1] for j in lev]
        mask[f, :n] = 1.0
    g = torch.tensor(np.stack([gg for gg, _ in grids]))
    w = torch.tensor(np.stack([ww for _, ww in grids]))
    lk = torch.tensor(np.stack(lks))
    for chunk in (None, 3):
        r = estep_chunked(lk, g, w, torch.tensor(X), torch.tensor(al), torch.tensor(de), torch.tensor(mask),
                          seq_chunk=chunk)
        for f in range(3):
            np.testing.assert_allclose(r.xi[f].numpy(), refs[f].xi, rtol=1e-10, atol=1e-13)
            assert abs(float(r.log_ev[f]) - refs[f].log_evidence) <= 1e-9 * abs(refs[f].log_evidence)
            assert float(r.n_edges[f]) == refs[f].n_edges


def test_posterior_mean_matches_grid_bp_batch():
    grid, w = make_grid(8.0, 201)
    lk = _kernels(grid)[1]
    A = _data(20, 12, 3)
    alpha, delta = 0.7, 0.51
    X = alpha * A + np.sqrt(delta) * np.random.default_rng(4).standard_normal(A.shape)
    ref, _ = grid_bp_batch(grid, w, lk, X, alpha, delta)
    got = posterior_mean(torch.tensor(lk)[None], torch.tensor(grid), torch.tensor(w), torch.tensor(X)[None],
                         alpha, delta)[0].numpy()
    np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-12)
