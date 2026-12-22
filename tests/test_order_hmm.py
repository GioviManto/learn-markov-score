"""markov_score.order_hmm (E102's discrete-state arm) against brute-force enumeration."""
import itertools

import numpy as np
import pytest

from markov_score import order_hmm as oh


def _model(C, q, seed):
    rng = np.random.default_rng(seed)
    T = rng.dirichlet(np.ones(C), size=C ** q).reshape((C,) * q + (C,))
    pi = rng.dirichlet(np.ones(C ** q)).reshape((C,) * q)
    return oh.OrderHMM(T=T, pi=pi, mu=rng.normal(size=C), s2=rng.uniform(0.2, 1.0, size=C))


def _brute(model, X, alpha, delta):
    """Posterior means of a_t, the z-marginals and the log-likelihood, by enumerating every z sequence."""
    C, q = model.C, model.q
    B, L = X.shape
    v = alpha ** 2 * model.s2 + delta
    means, gz, ll = np.zeros((B, L)), np.zeros((B, L, C)), np.zeros(B)
    for b in range(B):
        tot = 0.0
        for z in itertools.product(range(C), repeat=L):
            p = model.pi[z[:q]]
            for t in range(q, L):
                p *= model.T[z[t - q:t + 1]]
            for t in range(L):
                p *= np.exp(-0.5 * (X[b, t] - alpha * model.mu[z[t]]) ** 2 / v[z[t]]) / np.sqrt(2 * np.pi * v[z[t]])
            tot += p
            for t in range(L):
                zt = z[t]
                gz[b, t, zt] += p
                means[b, t] += p * (model.mu[zt] + alpha * model.s2[zt] / v[zt] * (X[b, t] - alpha * model.mu[zt]))
        means[b] /= tot
        gz[b] /= tot
        ll[b] = np.log(tot)
    return means, gz, ll


@pytest.mark.parametrize("C,q,L", [(3, 1, 5), (2, 2, 6), (2, 3, 6)])
def test_noisy_posterior_means_and_likelihood(C, q, L):
    m = _model(C, q, C + q)
    X = np.random.default_rng(1).normal(size=(3, L))
    means, gz, ll = _brute(m, X, 0.7, 0.4)
    np.testing.assert_allclose(oh.posterior_means(m, X, 0.7, 0.4), means, atol=1e-10)
    e, shift = oh._emissions(m, X, 0.7, 0.4)
    g, logc, _, _ = oh._forward_backward(m, e, want_xi=False)
    np.testing.assert_allclose(g, gz, atol=1e-10)
    np.testing.assert_allclose(logc.sum(1) + shift.sum(1), ll, atol=1e-10)


@pytest.mark.parametrize("C,q", [(2, 1), (2, 2)])
def test_expected_transition_counts(C, q):
    m = _model(C, q, 7)
    A = np.random.default_rng(2).normal(size=(2, 5))
    e, _ = oh._emissions(m, A, 1.0, 0.0)
    _, _, xi, first = oh._forward_backward(m, e, want_xi=True)
    ref = np.zeros((C,) * (q + 1))
    reff = np.zeros((C,) * q)
    v = m.s2
    for b in range(len(A)):
        tot, acc, accf = 0.0, np.zeros_like(ref), np.zeros_like(reff)
        for z in itertools.product(range(C), repeat=A.shape[1]):
            p = m.pi[z[:q]]
            for t in range(q, A.shape[1]):
                p *= m.T[z[t - q:t + 1]]
            for t in range(A.shape[1]):
                p *= np.exp(-0.5 * (A[b, t] - m.mu[z[t]]) ** 2 / v[z[t]]) / np.sqrt(2 * np.pi * v[z[t]])
            tot += p
            accf[z[:q]] += p
            for t in range(q, A.shape[1]):
                acc[z[t - q:t + 1]] += p
        ref += acc / tot
        reff += accf / tot
    np.testing.assert_allclose(xi.reshape(ref.shape), ref, atol=1e-10)
    np.testing.assert_allclose(first, reff, atol=1e-10)


def test_em_monotone_and_recovers_states():
    rng = np.random.default_rng(3)
    C, q, L, B = 3, 2, 32, 200
    true = _model(C, q, 11)
    true = oh.with_params(true, mu=np.array([-2.0, 0.0, 2.0]), s2=np.full(3, 0.1))
    z = np.zeros((B, L), int)
    for b in range(B):
        flat = rng.choice(C ** q, p=true.pi.ravel())
        z[b, :q] = np.unravel_index(flat, (C,) * q)
        for t in range(q, L):
            z[b, t] = rng.choice(C, p=true.T[tuple(z[b, t - q:t])])
    A = true.mu[z] + np.sqrt(true.s2[z]) * rng.standard_normal((B, L))
    m = oh.OrderHMM.init(A, C, q, np.random.default_rng(0))
    lls = []
    for _ in range(30):
        m, ll = oh.em_step(m, A)
        lls.append(ll)
    assert np.all(np.diff(lls) > -1e-6 * abs(lls[-1]))
    np.testing.assert_allclose(np.sort(m.mu), true.mu, atol=0.05)
    np.testing.assert_allclose(m.T.sum(-1), 1.0, atol=1e-12)


def test_fit_em_selects_on_validation():
    rng = np.random.default_rng(4)
    A, V = rng.normal(size=(50, 20)), rng.normal(size=(50, 20))
    m0 = oh.OrderHMM.init(A, 4, 1, np.random.default_rng(1))
    k, info = oh.fit_em(m0, A, V, checkpoints=(0, 2, 5), max_iter=5)
    assert info["checkpoint"] in (0, 2, 5) and np.isfinite(info["val_ll"])
    assert info["val_ll"] == pytest.approx(oh.log_likelihood(k, V) / V.size)
