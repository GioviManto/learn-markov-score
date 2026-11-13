"""markov_score.tree_bp (E82): BP on a binary tree with hidden internal nodes.

Three independent checks of the same recursion: the Gaussian closed form (leaves jointly Gaussian), a brute-force sum
over every node of a small tree on the same grid, and the E-step's own invariants (link count, evidence equal to
tree_bp_batch's, EM never lowering the evidence)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from markov_score import tree_bp as tb
from markov_score.bp_grid import make_grid
from markov_score.kernels import GaussianAR1Kernel, MixtureInnovationKernel
from markov_score.noising import alpha_delta
from markov_score.priors import LaplaceAR1

RHO = 0.85


def test_the_leaf_covariance_is_rho_to_twice_the_height_of_the_common_ancestor():
    c = tb.leaf_covariance(RHO, 3)
    assert c.shape == (8, 8) and np.allclose(np.diag(c), 1.0) and np.allclose(c, c.T)
    assert c[0, 1] == pytest.approx(RHO ** 2)          # siblings
    assert c[0, 2] == c[1, 3] == pytest.approx(RHO ** 4)
    assert c[0, 7] == c[3, 4] == pytest.approx(RHO ** 6)
    assert np.linalg.eigvalsh(c).min() > 0


def test_sampled_leaves_have_that_covariance():
    rng = np.random.default_rng(0)
    for noise in (tb.gaussian_noise(RHO), tb.laplace_noise(RHO)):
        A = tb.sample_leaves(RHO, noise, rng, 40_000, 3)
        np.testing.assert_allclose(np.cov(A.T), tb.leaf_covariance(RHO, 3), atol=0.03)


@pytest.mark.parametrize("depth", [1, 3, 5])
def test_gaussian_tree_matches_the_closed_form(depth):
    """With a Gaussian kernel the leaves are jointly Gaussian, so E[a | x] = alpha S (alpha^2 S + Delta I)^-1 x."""
    grid, w = make_grid(8.0, 401)
    lk = GaussianAR1Kernel(rho=RHO, q=1 - RHO ** 2).log_transition_matrix(grid)
    rng = np.random.default_rng(1)
    A = tb.sample_leaves(RHO, tb.gaussian_noise(RHO), rng, 16, depth)
    S = tb.leaf_covariance(RHO, depth)
    for t in (0.05, 0.3215, 3.0):
        al, de = alpha_delta(t)
        X = al * A + np.sqrt(de) * rng.standard_normal(A.shape)
        m, v, log_ev = tb.tree_bp_batch(grid, w, lk, X, al, de, return_evidence=True)
        gain = al * S @ np.linalg.inv(al ** 2 * S + de * np.eye(len(S)))
        exact = X @ gain.T
        np.testing.assert_allclose(m, exact, rtol=0, atol=1e-9)
        np.testing.assert_allclose(v, np.broadcast_to(np.diag(S - gain @ (al * S)), v.shape), rtol=0, atol=1e-9)
        cov_x = al ** 2 * S + de * np.eye(len(S))
        exact_ev = -0.5 * np.einsum("bi,ij,bj->b", X, np.linalg.inv(cov_x), X) - 0.5 * np.linalg.slogdet(2 * np.pi * cov_x)[1]
        np.testing.assert_allclose(log_ev, exact_ev, rtol=0, atol=1e-8)


def _brute_force(grid, w, K, mu, x, al, de):
    """Posterior means of the 4 leaves and the pair posterior of every link of a depth-2 tree, by summing over all
    7 nodes on the grid (the discretised model, no message passing)."""
    N = len(grid)
    ell = np.exp(-0.5 * (x[:, None] - al * grid[None, :]) ** 2 / de)             # (4, N)
    # nodes: r; c0, c1; leaves l0, l1 (children of c0), l2, l3 (children of c1)
    below = [(K * (w * ell[2 * c])[:, None]).sum(0) * (K * (w * ell[2 * c + 1])[:, None]).sum(0) for c in (0, 1)]
    up = [(K * (w * below[c])[:, None]).sum(0) for c in (0, 1)]                  # function of the root
    Z = float((mu * w * up[0] * up[1]).sum())
    means = np.empty(4)
    for leaf in range(4):
        c, other = leaf // 2, 1 - leaf // 2
        sib = leaf ^ 1
        # p(leaf = j) = sum_{r, c} mu_r K[c, r] up_other(r) K[sib, c] ell_sib K[j, c] ell_leaf(j)
        root_side = (K * (mu * w * up[other])[None, :]).sum(1)                   # function of c
        sib_side = (K * (w * ell[sib])[:, None]).sum(0)                          # function of c
        post = (K * (w * root_side * sib_side)[None, :]).sum(1) * ell[leaf]
        means[leaf] = float((grid * post * w).sum() / (post * w).sum())
    xi = np.zeros((N, N))
    for c in (0, 1):                                                             # links root -> c
        joint = (below[c] * w)[:, None] * K * (mu * w * up[1 - c])[None, :]
        xi += joint / joint.sum()
        root_side = (K * (mu * w * up[1 - c])[None, :]).sum(1)
        for leaf in (2 * c, 2 * c + 1):                                          # links c -> leaf
            sib_side = (K * (w * ell[leaf ^ 1])[:, None]).sum(0)
            joint = (ell[leaf] * w)[:, None] * K * (root_side * sib_side * w)[None, :]
            xi += joint / joint.sum()
    return means, xi, Z


def test_laplace_tree_matches_a_brute_force_sum_on_the_same_grid():
    grid, w = make_grid(6.0, 61)
    lk = LaplaceAR1(RHO).log_transition_matrix(grid)
    K, mu = np.exp(lk), np.exp(-0.5 * grid ** 2) / np.sqrt(2 * np.pi)
    rng = np.random.default_rng(2)
    x = rng.standard_normal(4)
    al, de = alpha_delta(0.3215)
    means, xi, Z = _brute_force(grid, w, K, mu, x, al, de)
    m, _, log_ev = tb.tree_bp_batch(grid, w, lk, x[None], al, de, return_evidence=True)
    np.testing.assert_allclose(m[0], means, rtol=0, atol=1e-12)
    st = tb.tree_e_step(grid, w, lk, x[None], al, de)
    np.testing.assert_allclose(st.xi, xi, rtol=0, atol=1e-12)
    assert st.n_edges == 6 and st.xi.sum() == pytest.approx(6.0, abs=1e-10)
    assert st.site1.sum() == pytest.approx(1.0, abs=1e-12)
    # the evidence, with the Gaussian normalisers of the four noise terms restored
    exact = np.log(Z) + 4 * (-0.5 * np.log(2 * np.pi * de))
    assert log_ev[0] == pytest.approx(exact, abs=1e-10) and st.log_evidence == pytest.approx(exact, abs=1e-10)


def test_the_e_step_agrees_with_the_bp_evidence_and_chunks_do_not_matter():
    grid, w = make_grid(8.0, 101)
    lk = LaplaceAR1(RHO).log_transition_matrix(grid)
    rng = np.random.default_rng(3)
    A = tb.sample_leaves(RHO, tb.laplace_noise(RHO), rng, 20, 4)
    al, de = alpha_delta(0.4665)
    X = al * A + np.sqrt(de) * rng.standard_normal(A.shape)
    m1, _, ev1 = tb.tree_bp_batch(grid, w, lk, X, al, de, return_evidence=True, chunk=None)
    m2, _, ev2 = tb.tree_bp_batch(grid, w, lk, X, al, de, return_evidence=True, chunk=7)
    np.testing.assert_allclose(m1, m2, atol=1e-13)
    np.testing.assert_allclose(ev1, ev2, atol=1e-10)
    a, b = tb.tree_e_step(grid, w, lk, X, al, de, chunk=64), tb.tree_e_step(grid, w, lk, X, al, de, chunk=7)
    np.testing.assert_allclose(a.xi, b.xi, atol=1e-11)
    assert a.log_evidence == pytest.approx(float(ev1.sum()), abs=1e-8)
    assert a.n_edges == 20 * 30 and a.xi.sum() == pytest.approx(20 * 30, abs=1e-8)


def test_a_wrong_number_of_leaves_is_refused():
    grid, w = make_grid(8.0, 41)
    lk = LaplaceAR1(RHO).log_transition_matrix(grid)
    with pytest.raises(ValueError):
        tb.tree_bp_batch(grid, w, lk, np.zeros((2, 6)), 0.9, 0.2)


def test_em_through_tree_bp_never_lowers_the_evidence_and_moves_towards_the_truth():
    grid, w = make_grid(8.0, 101)
    rng = np.random.default_rng(4)
    A = tb.sample_leaves(RHO, tb.laplace_noise(RHO), rng, 96, 4)
    groups = []
    for t, rows in zip((0.05, 0.2216, 0.9821), np.array_split(np.arange(len(A)), 3)):
        al, de = alpha_delta(t)
        groups.append((al * A[rows] + np.sqrt(de) * rng.standard_normal(A[rows].shape), al, de))
    k0 = MixtureInnovationKernel.init(4, rho=0.3, var=0.8, rng=np.random.default_rng(0))
    k, trace, saved = tb.fit_tree_em(k0, grid, w, groups, n_iters=25, checkpoints={0, 10, 25})
    ev = np.array(trace["log_evidence"])
    assert len(ev) == 25 and sorted(saved) == [0, 10, 25]
    assert (np.diff(ev) >= -1e-9 * trace["n_edges"]).all(), np.diff(ev).min()
    assert abs(k.rho - RHO) < abs(k0.rho - RHO) and abs(k.rho - RHO) < 0.1
    assert saved[0] is k0 and saved[25] is k


def test_the_permutation_of_two_sibling_leaves_permutes_the_answer():
    """Swapping the observations of two sibling leaves swaps their posterior means and leaves the others alone."""
    grid, w = make_grid(8.0, 101)
    lk = LaplaceAR1(RHO).log_transition_matrix(grid)
    rng = np.random.default_rng(5)
    x = rng.standard_normal((1, 8))
    al, de = alpha_delta(0.3215)
    m = tb.tree_bp_batch(grid, w, lk, x, al, de)[0][0]
    for i, j in itertools.islice(((0, 1), (2, 3), (6, 7)), 3):
        xs = x.copy()
        xs[0, [i, j]] = xs[0, [j, i]]
        ms = tb.tree_bp_batch(grid, w, lk, xs, al, de)[0][0]
        expect = m.copy()
        expect[[i, j]] = expect[[j, i]]
        np.testing.assert_allclose(ms, expect, atol=1e-12)
