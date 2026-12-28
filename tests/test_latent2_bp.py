"""markov_score.latent2_bp against brute-force dense BP over the Gc Ga joint states, on small random kernels."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from markov_score.bp_grid import make_grid
from markov_score.latent2_bp import Latent2, latent2_bp_batch, latent2_e_step, normalise_ka, normalise_kc


def _kernel(rng, gc, wc, ga, wa):
    lkc = normalise_kc(-0.5 * (gc[:, None] - 0.7 * gc[None, :] - 0.1) ** 2 / 0.4 + 0.3 * rng.standard_normal((len(gc),) * 2), wc)
    mean = 0.5 * ga[None, None, :] + 0.4 * gc[None, :, None]
    lka = normalise_ka(-0.5 * (ga[:, None, None] - mean) ** 2 / 0.3 + 0.3 * rng.standard_normal((len(ga), len(gc), len(ga))), wa)
    return lkc, lka


def _dense(gc, wc, ga, wa, lkc, lka, log_mu, X, alpha, delta):
    """Dense forward-backward over the joint state s = (j, i) -> index j * Ga + i."""
    Gc, Ga = len(gc), len(ga)
    kc, ka = np.exp(lkc), np.exp(lka)
    T = np.einsum("cj,kji->ckji", kc, ka).reshape(Gc * Ga, Gc * Ga)          # T[s', s]
    w = np.outer(wc, wa).ravel()
    A = np.tile(ga, Gc)
    C = np.repeat(gc, Ga)
    mu = np.exp(log_mu).ravel()
    out_m, out_c, xi_c, xi_a, s1, ll = [], [], np.zeros((Gc, Gc)), np.zeros((Ga, Gc, Ga)), np.zeros(Gc * Ga), 0.0
    for x in X:
        ph = np.exp(-0.5 * (x[:, None] - alpha * A[None, :]) ** 2 / delta)
        ph_max = np.exp(-0.5 * (x[:, None] - alpha * ga[None, :]) ** 2 / delta).max(axis=1)
        ph = ph / ph_max[:, None]
        L = len(x)
        f = np.zeros((L, len(w)))
        n = np.zeros(L)
        f[0] = mu * ph[0]
        for t in range(L):
            if t:
                f[t] = (T @ (w * f[t - 1])) * ph[t]
            n[t] = (w * f[t]).sum()
            f[t] /= n[t]
        b = np.ones((L, len(w)))
        for t in range(L - 2, -1, -1):
            b[t] = T.T @ (w * ph[t + 1] * b[t + 1]) / n[t + 1]
        post = f * b * w[None]
        out_m.append(post @ A)
        out_c.append(post @ C)
        s1 += post[0]
        for t in range(1, L):
            pair = (w * ph[t] * b[t])[:, None] * T * (f[t - 1] * w)[None, :] / n[t]       # [s', s]
            p4 = pair.reshape(Gc, Ga, Gc, Ga)                                          # [c, k, j, i]
            xi_c += p4.sum(axis=(1, 3))
            xi_a += np.transpose(p4.sum(axis=0), (0, 1, 2))                           # [k, j, i]
        ll += np.log(n).sum()
    return np.array(out_m), np.array(out_c), xi_c, xi_a, s1.reshape(Gc, Ga), ll


@pytest.fixture
def setup():
    rng = np.random.default_rng(0)
    gc, wc = make_grid(3.0, 7)
    ga, wa = make_grid(3.0, 9)
    lkc, lka = _kernel(rng, gc, wc, ga, wa)
    log_mu = -0.5 * gc[:, None] ** 2 - 0.5 * ga[None, :] ** 2
    log_mu -= np.log((np.exp(log_mu) * np.outer(wc, wa)).sum())
    X = rng.standard_normal((5, 6))
    return gc, wc, ga, wa, lkc, lka, log_mu, X


def test_means_match_dense(setup):
    gc, wc, ga, wa, lkc, lka, log_mu, X = setup
    K = Latent2.from_logs(gc, wc, ga, wa, lkc, lka)
    m, v, cm = latent2_bp_batch(K, X, 0.8, 0.5, log_mu, return_c=True)
    dm, dc, *_ = _dense(gc, wc, ga, wa, lkc, lka, log_mu, X, 0.8, 0.5)
    np.testing.assert_allclose(m, dm, atol=1e-10)
    np.testing.assert_allclose(cm, dc, atol=1e-10)
    assert np.all(v > 0)


def test_e_step_matches_dense(setup):
    gc, wc, ga, wa, lkc, lka, log_mu, X = setup
    K = Latent2.from_logs(gc, wc, ga, wa, lkc, lka)
    xi_c, xi_a, s1, ll = latent2_e_step(K, X, 0.8, 0.5, log_mu)
    _, _, dxc, dxa, ds1, dll = _dense(gc, wc, ga, wa, lkc, lka, log_mu, X, 0.8, 0.5)
    np.testing.assert_allclose(xi_c, dxc, atol=1e-10)
    np.testing.assert_allclose(xi_a, dxa, atol=1e-10)
    np.testing.assert_allclose(s1, ds1, atol=1e-10)
    assert abs(ll - dll) < 1e-8
    B, L = X.shape
    assert abs(xi_c.sum() - B * (L - 1)) < 1e-9 and abs(xi_a.sum() - B * (L - 1)) < 1e-9 and abs(s1.sum() - B) < 1e-9


def test_chunking_is_exact(setup):
    gc, wc, ga, wa, lkc, lka, log_mu, X = setup
    K = Latent2.from_logs(gc, wc, ga, wa, lkc, lka)
    a = latent2_bp_batch(K, X, 0.8, 0.5, log_mu, chunk=None)[0]
    b = latent2_bp_batch(K, X, 0.8, 0.5, log_mu, chunk=2)[0]
    np.testing.assert_allclose(a, b, atol=1e-12)
    e1 = latent2_e_step(K, X, 0.8, 0.5, log_mu, chunk=None)
    e2 = latent2_e_step(K, X, 0.8, 0.5, log_mu, chunk=2)
    for x, y in zip(e1, e2):
        np.testing.assert_allclose(x, y, atol=1e-10)


def test_stationary_is_a_fixed_point(setup):
    gc, wc, ga, wa, lkc, lka, *_ = setup
    K = Latent2.from_logs(gc, wc, ga, wa, lkc, lka)
    mu = K.stationary()
    T = np.einsum("cj,kji->ckji", np.exp(lkc), np.exp(lka)).reshape(len(gc) * len(ga), -1)
    w = np.outer(wc, wa).ravel()
    np.testing.assert_allclose(T @ (w * mu.ravel()), mu.ravel(), atol=1e-9)
    assert abs((mu.ravel() * w).sum() - 1) < 1e-10


def test_first_order_case_equals_scalar_bp():
    """When Ka(a' | c, a) ignores c, a is a first-order chain on its own and the 2-D BP is scalar grid BP."""
    from markov_score.bp_grid import grid_bp_batch
    rng = np.random.default_rng(1)
    gc, wc = make_grid(3.0, 5)
    ga, wa = make_grid(4.0, 41)
    lkc = normalise_kc(rng.standard_normal((5, 5)), wc)
    lk1 = -0.5 * (ga[:, None] - 0.8 * ga[None, :]) ** 2 / 0.36
    lka = normalise_ka(np.broadcast_to(lk1[:, None, :], (41, 5, 41)).copy(), wa)
    log_mu_a = -0.5 * ga ** 2 / (0.36 / (1 - 0.64))
    log_mu = np.log(np.full(5, 1.0 / wc.sum()))[:, None] + log_mu_a[None, :]
    X = rng.standard_normal((4, 8))
    m = latent2_bp_batch(Latent2.from_logs(gc, wc, ga, wa, lkc, lka), X, 0.7, 0.6, log_mu)[0]
    ref = grid_bp_batch(ga, wa, lka[:, 0, :], X, 0.7, 0.6, log_mu_a)[0]
    np.testing.assert_allclose(m, ref, atol=1e-8)


def test_float32_agrees_with_float64(setup):
    import torch
    gc, wc, ga, wa, lkc, lka, log_mu, X = setup
    K64 = Latent2.from_logs(gc, wc, ga, wa, lkc, lka)
    K32 = Latent2.from_logs(gc, wc, ga, wa, lkc, lka, dtype=torch.float32)
    np.testing.assert_allclose(latent2_bp_batch(K32, X, 0.8, 0.5, log_mu)[0], latent2_bp_batch(K64, X, 0.8, 0.5, log_mu)[0],
                               atol=1e-5)
    e32, e64 = latent2_e_step(K32, X, 0.8, 0.5, log_mu), latent2_e_step(K64, X, 0.8, 0.5, log_mu)
    for a, b in zip(e32[:3], e64[:3]):
        np.testing.assert_allclose(a, b, atol=1e-5)
    assert abs(e32[3] - e64[3]) < 1e-4
    np.testing.assert_allclose(K32.stationary(), K64.stationary(), atol=1e-6)   # K32 holds float32-rounded kernels


# ---- E101's amendment of 28 Dec 2026: a window near float32's limit is recomputed in float64

def _narrow_chain():
    """a narrow kernel (one-step sd 0.3 for c, 0.2 for a) on [-14, 14] and windows of 6 sites; window 1 jumps by 9 in one step."""
    gc = np.linspace(-14, 14, 57)
    ga = np.linspace(-14, 14, 71)
    wc, wa = np.gradient(gc), np.gradient(ga)
    lkc = -0.5 * ((gc[:, None] - 0.9 * gc[None, :]) / 0.3) ** 2
    mean = 0.5 * ga[None, :] + 0.5 * gc[:, None]                                      # [j, i]
    lka = -0.5 * ((ga[:, None, None] - mean[None]) / 0.2) ** 2
    X = np.array([[0.1, 0.0, -0.1, 0.1, 0.0, 0.1], [0.0, 0.1, 9.0, 8.5, 8.0, 7.5], [0.3, 0.2, 0.2, 0.1, 0.0, 0.0]])
    return gc, wc, ga, wa, lkc, lka, X


def _both(arrays):
    gc, wc, ga, wa, lkc, lka, X = arrays
    K64 = Latent2.from_logs(gc, wc, ga, wa, lkc, lka)
    K32 = Latent2.from_logs(gc, wc, ga, wa, lkc, lka, dtype=torch.float32)
    return K32, K64, X, np.log(np.maximum(K64.stationary(), 1e-300))


def test_a_window_with_a_large_jump_is_not_lost_in_float32():
    K32, K64, X, log_mu = _both(_narrow_chain())
    m64 = latent2_bp_batch(K64, X, 0.9, 0.05, log_mu)
    assert np.isfinite(m64[0]).all()
    m32 = latent2_bp_batch(K32, X, 0.9, 0.05, log_mu, return_c=True)
    for a in m32:
        assert np.isfinite(a).all()
    np.testing.assert_allclose(m32[0], m64[0], atol=1e-4)
    np.testing.assert_allclose(m32[1], m64[1], atol=1e-4)


def test_the_e_step_keeps_a_window_with_a_large_jump_in_float32():
    K32, K64, X, log_mu = _both(_narrow_chain())
    e32, e64 = latent2_e_step(K32, X, 0.9, 0.05, log_mu), latent2_e_step(K64, X, 0.9, 0.05, log_mu)
    assert np.isfinite(e32[3])
    np.testing.assert_allclose(e32[3], e64[3], rtol=1e-6)
    assert np.isclose(e32[0].sum(), len(X) * (X.shape[1] - 1)) and np.isclose(e32[1].sum(), len(X) * (X.shape[1] - 1))
    for a, b in zip(e32[:3], e64[:3]):
        np.testing.assert_allclose(a, b, atol=1e-4)


def test_ordinary_windows_keep_the_float32_recursion_bit_for_bit(monkeypatch):
    import markov_score.latent2_bp as mod
    K32, _, X, log_mu = _both(_narrow_chain())
    calm = X[[0, 2]]
    new = latent2_bp_batch(K32, calm, 0.9, 0.05, log_mu)[0]
    monkeypatch.setattr(mod, "FLOAT32_LOW", 0.0)                                       # the guard off
    old = latent2_bp_batch(K32, calm, 0.9, 0.05, log_mu)[0]
    assert np.array_equal(new, old)


def test_the_loglikelihood_of_the_groups_keeps_the_jump_too():
    from markov_score.latent2_kernel import latent2_loglik
    K32, K64, X, log_mu = _both(_narrow_chain())
    a, b = latent2_loglik(K32, [(X, 0.9, 0.05)], log_mu), latent2_loglik(K64, [(X, 0.9, 0.05)], log_mu)
    assert np.isfinite(a) and np.isclose(a, b, rtol=1e-6)
