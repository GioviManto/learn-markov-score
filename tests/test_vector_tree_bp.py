"""E103's vector-state BP, coupled chain and particle smoother."""
import numpy as np
import pytest
import torch

from markov_score import coupled_chain as cc
from markov_score.bp_grid import grid_bp_batch, make_grid
from markov_score.kernel_readings import stationary_law
from markov_score.vector_particle import smooth_means
from markov_score.vector_tree_bp import FactorisedKernel, scalar_factor_bp, vector_bp_batch

RHO = 0.9


def _noisy(rng, d, lam, n=6, L=8, alpha=0.8, delta=0.36):
    v = cc.draw_v(rng, (n, 200 + L, d))
    A = cc.chain_from_v(v, RHO, lam, 200)
    return alpha * A + np.sqrt(delta) * rng.standard_normal(A.shape), alpha, delta


def _dense_bp(grid, w, log_f1, log_fcs, X, alpha, delta):
    """Brute-force forward-backward on the product grid with the dense G^d x G^d matrix (d <= 2)."""
    d, G = X.shape[2], len(grid)
    if d == 1:
        K, W = np.exp(log_f1), w
        states = grid[:, None]
    else:
        f1, f2 = np.exp(log_f1), np.exp(log_fcs[0])
        # K[(x1, x2), (y1, y2)] = f1[x1, y1] f2[y1, x1, y2, x2]
        K = np.einsum("Aa,aAbB->ABab", f1, f2).reshape(G * G, G * G)
        W = np.outer(w, w).ravel()
        g1, g2 = np.meshgrid(grid, grid, indexing="ij")
        states = np.stack([g1.ravel(), g2.ravel()], axis=1)
    p = np.full(len(W), 1.0 / W.sum())
    for _ in range(20000):
        q = K @ (p * W)
        q /= q @ W
        if np.max(np.abs(q - p)) < 1e-14 * q.max():
            break
        p = q
    B, L, _ = X.shape
    ell = np.exp(-0.5 * ((X[:, :, None, :] - alpha * states[None, None]) ** 2).sum(-1) / delta)   # (B, L, S)
    fw = np.empty((L, B, len(W)))
    f = np.tile(p, (B, 1))
    for t in range(L):
        f = f / f.sum(1, keepdims=True)
        fw[t] = f
        f = (K @ (f * ell[:, t] * W).T).T
    bk = np.ones((B, len(W)))
    out = np.empty((B, L, d))
    for t in range(L - 1, -1, -1):
        post = fw[t] * ell[:, t] * bk * W
        post /= post.sum(1, keepdims=True)
        out[:, t] = post @ states
        bk = (K.T @ (ell[:, t] * bk * W).T).T
        bk /= bk.sum(1, keepdims=True)
    return out


def test_d1_equals_grid_bp():
    rng = np.random.default_rng(0)
    grid, w = make_grid(5.0, 41)
    X, al, de = _noisy(rng, 1, 0.0)
    f1 = cc.log_f1(grid, w, RHO)
    m = vector_bp_batch(FactorisedKernel(grid, w, f1), X, al, de)
    ref = grid_bp_batch(grid, w, f1, X[:, :, 0], al, de, np.log(stationary_law(f1, w)))[0]
    np.testing.assert_allclose(m[:, :, 0], ref, atol=1e-9)


@pytest.mark.parametrize("lam", [0.0, 0.5])
def test_d2_equals_dense(lam):
    rng = np.random.default_rng(1)
    grid, w = make_grid(5.0, 17)
    X, al, de = _noisy(rng, 2, lam)
    f1, fcs = cc.true_factors(grid, w, RHO, lam, 2)
    m = vector_bp_batch(FactorisedKernel(grid, w, f1, fcs), X, al, de)
    np.testing.assert_allclose(m, _dense_bp(grid, w, f1, fcs, X, al, de), atol=1e-9)


def test_chunking_and_d3_product_case():
    """At lam = 0 the coordinates are independent: joint BP at d = 3 equals scalar BP per coordinate."""
    rng = np.random.default_rng(2)
    grid, w = make_grid(5.0, 13)
    X, al, de = _noisy(rng, 3, 0.0, n=5)
    f1, fcs = cc.true_factors(grid, w, RHO, 0.0, 3)
    ker = FactorisedKernel(grid, w, f1, fcs)
    m = vector_bp_batch(ker, X, al, de)
    np.testing.assert_allclose(vector_bp_batch(ker, X, al, de, chunk=2), m, atol=1e-12)
    marg = [cc.log_marginal_kernel(grid, w, RHO, 0.0, c) for c in (1, 2, 3)]
    np.testing.assert_allclose(scalar_factor_bp(grid, w, marg, X, al, de), m, atol=1e-8)


def _gauss_factors(grid, w, rho, lam):
    """A Gaussian version of the coupled chain (v ~ N(0, 1)): its exact posterior is closed form."""
    q, beta = np.sqrt(1 - rho ** 2), np.sqrt(1 - lam ** 2)
    e = (grid[:, None] - rho * grid[None, :]) / q
    f1 = cc._normalise(-0.5 * e ** 2, w, 0)
    i, j, k, l = np.meshgrid(grid, grid, grid, grid, indexing="ij")
    r = ((l - rho * k) / q - lam * (j - rho * i) / q) / beta
    return f1, cc._normalise(-0.5 * r ** 2, w, 3)


def test_coupled_gaussian_posterior_mean():
    """Coupled Gaussian chain, d = 3: joint BP's means equal the Gaussian conditional mean within grid error."""
    rng = np.random.default_rng(3)
    rho, lam, L, d, al, de = 0.6, 0.5, 6, 3, 0.8, 0.36
    C = cc.coupling_matrix(d, lam)
    Q = (1 - rho ** 2) * C @ C.T                                   # innovation covariance of a_t
    # stationary covariance of the VAR(1) a_t = rho a_{t-1} + eta_t, eta ~ N(0, Q): P = Q / (1 - rho^2) = C C^T
    P = Q / (1 - rho ** 2)
    S = np.zeros((L * d, L * d))
    for s in range(L):
        for t in range(L):
            S[s * d:(s + 1) * d, t * d:(t + 1) * d] = rho ** abs(s - t) * P
    a = rng.multivariate_normal(np.zeros(L * d), S, size=4)
    X = al * a + np.sqrt(de) * rng.standard_normal(a.shape)
    exact = (X @ np.linalg.solve(al ** 2 * S + de * np.eye(L * d), al * S)).reshape(4, L, d)
    grid, w = make_grid(6.0, 25)
    f1, fc = _gauss_factors(grid, w, rho, lam)
    m = vector_bp_batch(FactorisedKernel(grid, w, f1, [fc, fc]), X.reshape(4, L, d), al, de)
    np.testing.assert_allclose(m, exact, atol=2e-3)


def test_chain_moments_and_marginals():
    rng = np.random.default_rng(4)
    lam = 0.5
    A = cc.chain_from_v(cc.draw_v(rng, (4000, 232, 3)), RHO, lam, 200)
    np.testing.assert_allclose(A.reshape(-1, 3).var(0), 1.0, atol=0.03)
    e = (A[:, 1:] - RHO * A[:, :-1]) / np.sqrt(1 - RHO ** 2)
    assert abs(np.corrcoef(e[..., 0].ravel(), e[..., 1].ravel())[0, 1] - lam) < 0.01
    for c in (1, 2, 3):
        means, sds = cc.marginal_components(c, lam)
        assert abs(np.mean(means ** 2 + sds ** 2) - 1.0) < 1e-12
    grid, w = make_grid(5.0, 31)
    for c in (1, 2, 3):
        K = np.exp(cc.log_marginal_kernel(grid, w, RHO, lam, c))
        np.testing.assert_allclose(w @ K, 1.0, atol=1e-12)
    np.testing.assert_allclose(cc.log_marginal_kernel(grid, w, RHO, lam, 1), cc.log_f1(grid, w, RHO), atol=1e-12)


@pytest.mark.parametrize("d,lam", [(1, 0.0), (2, 0.5)])
def test_particle_smoother_close_to_grid(d, lam):
    rng = np.random.default_rng(5)
    X, al, de = _noisy(rng, d, lam, n=3, L=10)
    grid, w = make_grid(5.0, 31)
    f1, fcs = cc.true_factors(grid, w, RHO, lam, d)
    ref = vector_bp_batch(FactorisedKernel(grid, w, f1, fcs), X, al, de)
    pm = smooth_means(X, al, de, RHO, lam, 2048, np.random.default_rng(6))
    assert np.sqrt(np.mean((pm - ref) ** 2) / np.mean(ref ** 2)) < 0.05


def test_particle_two_pass_equals_one_pass(monkeypatch):
    import markov_score.vector_particle as vp
    X, al, de = _noisy(np.random.default_rng(7), 2, 0.2, n=2, L=6)
    a = smooth_means(X, al, de, RHO, 0.2, 300, np.random.default_rng(8))
    monkeypatch.setattr(vp, "WHOLE_ENTRIES", 10)
    monkeypatch.setattr(vp, "PAIR_ENTRIES", 3000)
    b = smooth_means(X, al, de, RHO, 0.2, 300, np.random.default_rng(8))
    np.testing.assert_allclose(a, b, atol=1e-10)


def test_float32_pairs_match_log_pairs():
    import markov_score.vector_particle as vp
    rng = np.random.default_rng(9)
    for d, lam in ((1, 0.0), (3, 0.5)):
        mod = vp._Model(d, RHO, lam, 0.8, 0.36)
        a0, a1 = rng.standard_normal((50, d)), rng.standard_normal((60, d))
        k = mod.k_pairs(a0, a1).astype(float)
        lk = mod.log_k_pairs(a0, a1)
        keep = lk > lk.max() - 40                      # float32 drops what float64 keeps below ~exp(-87)
        ratio = k[keep] / np.exp(lk[keep])
        np.testing.assert_allclose(ratio / np.median(ratio), 1.0, rtol=1e-4)
        W = rng.random(60); W /= W.sum()
        np.testing.assert_allclose(vp._backward_weights(mod, a0, a1, W, 7), vp._backward_weights_log(mod, a0, a1, W, 7),
                                   rtol=1e-4, atol=1e-9)
