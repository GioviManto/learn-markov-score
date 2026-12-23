"""The batched torch E-step against the project's reference numpy E-step (markov_score.em)."""
import numpy as np
import pytest
import torch

from gridbp import engine  # noqa: I001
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


def _log_space(lk, lmu, g, w, x, al, de):
    """Forward-backward entirely in logarithms: slow, and safe at any scale. (means, evidence, xi) of one sequence."""
    from scipy.special import logsumexp
    L, lw = len(x), np.log(w)
    le = -0.5 * (x[:, None] - al * g) ** 2 / de - 0.5 * np.log(2 * np.pi * de)
    f, b = [lmu], [np.zeros(len(g))]
    for i in range(L - 1):
        f.append(logsumexp(lk + (f[-1] + le[i] + lw)[None], axis=1))
    for i in range(L - 1, 0, -1):
        b.insert(0, logsumexp(lk + (b[0] + le[i] + lw)[:, None], axis=0))
    ev = logsumexp(f[-1] + le[-1] + lw)
    means = np.array([(np.exp(f[i] + le[i] + b[i] + lw - ev) * g).sum() for i in range(L)])
    xi = sum(np.exp(lk + (f[i] + le[i] + lw)[None] + (b[i + 1] + le[i + 1] + lw)[:, None] - ev) for i in range(L - 1))
    return means, ev, xi


SPIKE = np.array([0.1, 0.3, 6.4, 11.6, 11.9, 9.0, 3.0, 0.2])


def _spike(spread):
    g = np.linspace(-14, 14, 561)
    w = np.full(561, 0.05); w[[0, -1]] *= 0.5
    lk = (-0.5 * (g[:, None] - 0.5 * g) ** 2 / spread ** 2 - 0.5 * np.log(2 * np.pi * spread ** 2))
    return g, w, lk


@pytest.mark.parametrize("spread", [0.44, 0.31, 0.2])
def test_a_long_spike_under_a_narrow_kernel(spread):
    """Calcium transients: sites near 12 under a kernel that expects much less, seen through an observation noise of 0.05. A site can cost
    more than 745 nats, beyond the smallest double, and products of two such factors go much earlier."""
    g, w, lk = _spike(spread)
    al, de = 1.0, 0.0025
    r = engine.estep(torch.tensor(lk)[None], torch.tensor(g), torch.tensor(w), torch.tensor(SPIKE)[None, None], al, de, return_means=True)
    m, ev, xi = _log_space(lk, -0.5 * g ** 2 - 0.5 * np.log(2 * np.pi), g, w, SPIKE, al, de)
    np.testing.assert_allclose(r.means[0, 0].numpy(), m, rtol=1e-9)
    np.testing.assert_allclose(float(r.per_seq[0, 0]), ev, rtol=1e-10)
    np.testing.assert_allclose(r.xi[0].numpy(), xi, atol=1e-9)


def test_the_fast_pass_is_used_unless_a_sum_gets_tiny():
    """Rescaling every message costs 15 to 30% on a GPU, so it happens only when an unscaled pass comes near underflow. Ordinary data: the fast
    pass, with the answer of the safe one. A hard enough spike: the safe pass, on its own, and also when it is asked for from the start."""
    g, w, lk = _spike(0.2)                               # the jump 0.3 -> 6.4 costs 490 nats: too much for the fast pass, exact in the safe one
    X = np.stack([0.5 * SPIKE / SPIKE.max(), SPIKE])
    args = lambda x: (torch.tensor(lk)[None], torch.tensor(g), torch.tensor(w), torch.tensor(x)[None], 1.0, 0.0025)      # noqa: E731
    calm, forced = (engine.estep(*args(X[:1]), return_means=True, safe=s) for s in (False, True))
    assert not calm.safe and forced.safe
    for k in ("xi", "site1", "means", "per_seq"):
        torch.testing.assert_close(getattr(calm, k), getattr(forced, k), rtol=1e-12, atol=1e-13)
    both, asked = engine.estep(*args(X), return_means=True), engine.estep(*args(X), return_means=True, safe=True)
    assert both.safe and torch.equal(both.xi, asked.xi) and torch.equal(both.means, asked.means)
    # in chunks, one spike among ordinary sequences must not leave the others behind
    parts = engine.estep_chunked(*args(X), return_means=True, seq_chunk=1)
    assert parts.safe
    torch.testing.assert_close(parts.xi, asked.xi, rtol=1e-12, atol=1e-13)


def test_a_jump_beyond_double_precision_stays_finite():
    """At spread 0.15 the jump 0.3 -> 6.4 is 41 standard deviations, 870 nats below the best way into 6.4. It is counted as 690 (`LOG_FLOOR`):
    not exact, but no message is empty, the statistics are finite and add up to the number of links, and every mean stays by its observation."""
    g, w, lk = _spike(0.15)
    r = engine.estep(torch.tensor(lk)[None], torch.tensor(g), torch.tensor(w), torch.tensor(SPIKE)[None, None], 1.0, 0.0025, return_means=True)
    assert torch.isfinite(r.per_seq).all() and abs(float(r.xi[0].sum()) - 7) < 1e-9
    assert float((r.means[0, 0] - torch.tensor(SPIKE)).abs().max()) < 0.6


def test_the_same_spike_in_the_other_two_engines():
    from gridbp import local, order2
    spread, al, de = 0.31, 1.0, 0.0025
    g, w, lk = _spike(spread)
    m, ev, _ = _log_space(lk, -0.5 * g ** 2 - 0.5 * np.log(2 * np.pi), g, w, SPIKE, al, de)
    log_k = lambda out, inn: -0.5 * (out[:, :, None] - 0.5 * inn[:, None]) ** 2 / spread ** 2 - 0.5 * np.log(2 * np.pi * spread ** 2)   # noqa: E731
    lm, lev = local.posterior(log_k, torch.tensor(SPIKE)[None], al, de, 14.0, 65)
    np.testing.assert_allclose(lm[0].numpy(), m, rtol=1e-6)
    np.testing.assert_allclose(float(lev[0]), ev, rtol=1e-6)
    # pairs, on a coarser problem with the same costs: a second-order kernel that ignores the second parent is the first-order chain
    g, x = np.linspace(-14, 14, 57), torch.tensor(SPIKE)[None, None]
    w = np.full(57, 0.5); w[[0, -1]] *= 0.5
    lk = -0.5 * (g[:, None] - 0.5 * g) ** 2 / spread ** 2 - 0.5 * np.log(2 * np.pi * spread ** 2)
    a = engine.estep(torch.tensor(lk)[None], torch.tensor(g), torch.tensor(w), x, al, 0.04, return_means=True)
    b = order2.estep(torch.tensor(lk)[None], torch.tensor(np.repeat(lk[:, :, None], 57, 2).reshape(1, 57, -1)), torch.tensor(g)[None],
                     torch.tensor(w)[None], x, al, 0.04, return_means=True)
    np.testing.assert_allclose(b.means.numpy(), a.means.numpy(), rtol=1e-9)
    np.testing.assert_allclose(b.per_seq.numpy(), a.per_seq.numpy(), rtol=1e-10)


def test_one_broken_fit_does_not_take_the_stack_down():
    from gridbp.mstep import GEMState, gem_step
    from gridbp.families import Energy
    fam, g = Energy(4), torch.linspace(-4, 4, 21, dtype=torch.float64).expand(2, -1)
    w, p = torch.full_like(g, 0.4), fam.init([0, 1])
    xi = torch.rand(2, 21, 21, dtype=torch.float64)
    one = gem_step(fam, {k: v[:1] for k, v in p.items()}, GEMState.fresh({k: v[:1] for k, v in p.items()}, 1e-2), xi[:1], torch.ones(1, dtype=torch.float64), g[:1], w[:1])[0]
    xi[1] = float("nan")
    two = gem_step(fam, p, GEMState.fresh(p, 1e-2), xi, torch.ones(2, dtype=torch.float64), g, w)[0]
    for k in p:
        assert torch.allclose(two[k][0], one[k][0], atol=1e-13) and torch.equal(two[k][1], p[k][1]), k
