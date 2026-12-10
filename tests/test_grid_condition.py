"""grid_condition: forward-backward and FFBS against brute-force enumeration on a tiny grid."""
from __future__ import annotations

import itertools

import numpy as np

from markov_score import grid_condition as gc


def _tiny(seed=0, G=4, L=4, B=3):
    rng = np.random.default_rng(seed)
    grid = np.linspace(-1.5, 1.5, G)
    w = np.full(G, grid[1] - grid[0])
    log_K = rng.normal(size=(G, G))
    log_K -= np.log((np.exp(log_K) * w[:, None]).sum(axis=0, keepdims=True))     # columns densities under w
    log_mu = rng.normal(size=G)
    E = rng.random((B, L, G)) + 0.05
    return grid, w, log_K, log_mu, E


def _brute(grid, w, log_K, log_mu, E):
    P, p0 = gc.transition(log_K, w), gc.first_site(log_mu, w)
    B, L, G = E.shape
    paths = list(itertools.product(range(G), repeat=L))
    out = np.zeros((B, L))
    probs = np.zeros((B, len(paths)))
    for n, path in enumerate(paths):
        pr = p0[path[0]] * np.prod([P[path[k + 1], path[k]] for k in range(L - 1)])
        probs[:, n] = pr * np.prod([E[:, k, path[k]] for k in range(L)], axis=0)
    probs /= probs.sum(axis=1, keepdims=True)
    for n, path in enumerate(paths):
        out += probs[:, n:n + 1] * grid[list(path)][None, :]
    return out, probs, paths


def test_posterior_means_match_enumeration():
    grid, w, log_K, log_mu, E = _tiny()
    exact, _, _ = _brute(grid, w, log_K, log_mu, E)
    got = gc.posterior_means(grid, gc.transition(log_K, w), E, gc.first_site(log_mu, w))
    assert np.allclose(got, exact, atol=1e-12)


def test_ffbs_path_frequencies_match_enumeration():
    grid, w, log_K, log_mu, E = _tiny(seed=1, G=3, L=3, B=1)
    _, probs, paths = _brute(grid, w, log_K, log_mu, E)
    rng = np.random.default_rng(2)
    P, p0 = gc.transition(log_K, w), gc.first_site(log_mu, w)
    draws = gc.sample(grid, P, np.repeat(E, 40000, axis=0), p0, rng)
    idx = {tuple(grid[list(p)]): n for n, p in enumerate(paths)}
    freq = np.bincount([idx[tuple(r)] for r in draws], minlength=len(paths)) / len(draws)
    assert np.max(np.abs(freq - probs[0])) < 0.01


def test_tent_evidence_pins_the_posterior_mean():
    grid = np.linspace(-2, 2, 41)
    E = gc.tent_evidence(grid, np.array([[0.333]]))
    assert np.isclose(E.sum(), 1.0) and np.isclose((E[0, 0] * grid).sum(), 0.333)


def test_observed_sites_fix_the_mean_and_unobserved_are_free():
    grid = np.linspace(-4, 4, 161)
    w = np.full(len(grid), grid[1] - grid[0])
    rho = 0.8
    log_K = -0.5 * (grid[:, None] - rho * grid[None, :]) ** 2 / (1 - rho**2)
    log_mu = -0.5 * grid**2
    E = np.ones((1, 3, len(grid)))
    E[0, 0] = gc.tent_evidence(grid, np.array([1.0]))[0]
    m = gc.posterior_means(grid, gc.transition(log_K, w), E, gc.first_site(log_mu, w))
    assert abs(m[0, 0] - 1.0) < 1e-9 and abs(m[0, 1] - rho) < 1e-3 and abs(m[0, 2] - rho**2) < 1e-3
