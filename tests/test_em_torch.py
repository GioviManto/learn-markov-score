"""The torch E-step, BP, mixture and MDN M-steps against the CPU originals (gate G2 of E152)."""
import numpy as np
import pytest
import torch

from markov_score import em, em_torch
from markov_score.bp_grid import grid_bp_batch, make_grid
from markov_score.energy_kernel import NeuralEnergyKernel
from markov_score.kernels import MDNKernel, MixtureInnovationKernel
from markov_score.priors import LaplaceAR1

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _groups(n=40, L=9, seed=0):
    r = np.random.default_rng(seed)
    A = np.stack([LaplaceAR1(0.85).sample(r, L) for _ in range(n)])
    out = []
    for s, t in ((slice(0, 15), 0.05), (slice(15, 22), 0.47), (slice(22, None), 2.0)):
        al, de = np.exp(-t), 1 - np.exp(-2 * t)
        out.append((al * A[s] + np.sqrt(de) * r.standard_normal(A[s].shape), al, de))
    return out


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("law", [None, "wide"])
def test_e_step_matches_the_original(device, law):
    grid, w = make_grid(8.0, 201)
    lk, g = LaplaceAR1(0.85).log_transition_matrix(grid), _groups()
    mu = None if law is None else -0.5 * grid ** 2 / 2.0 - 0.5 * np.log(4 * np.pi)
    a, b = em.e_step_multi(grid, w, lk, g, mu), em_torch.e_step_multi(grid, w, lk, g, mu, device=device)
    np.testing.assert_allclose(b.xi, a.xi, rtol=1e-9, atol=1e-13 * a.xi.max())
    np.testing.assert_allclose(b.site1, a.site1, rtol=1e-9, atol=1e-13)
    assert abs(b.log_evidence - a.log_evidence) < 1e-10 * abs(a.log_evidence)
    assert (a.n_edges, a.n_chains) == (b.n_edges, b.n_chains)
    X, al, de = g[1]
    c = em_torch.e_step(grid, w, lk, X, al, de, mu, device, rows=3)
    np.testing.assert_allclose(c.xi, em.e_step(grid, w, lk, X, al, de, mu).xi, rtol=1e-9, atol=1e-13 * c.xi.max())


@pytest.mark.parametrize("device", DEVICES)
def test_posterior_mean_matches_grid_bp(device):
    grid, w = make_grid(8.0, 201)
    lk = LaplaceAR1(0.85).log_transition_matrix(grid)
    for X, al, de in _groups():
        np.testing.assert_allclose(em_torch.posterior_mean(grid, w, lk, X, al, de, device=device, rows=4),
                                   grid_bp_batch(grid, w, lk, X, al, de)[0], atol=1e-11)


def test_lost_mass_raises():
    grid, w = make_grid(8.0, 101)
    narrow = -0.5 * ((grid[:, None] - grid[None, :]) / 0.01) ** 2
    with pytest.raises(FloatingPointError):
        em_torch.e_step(grid, w, narrow, np.array([[-7.0, 7.0, -7.0]]), 1.0, 1e-3)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("C", [1, 4])
def test_the_mdn_with_its_own_m_step_follows_the_original(device, C):
    grid, w = make_grid(8.0, 201)
    ref = MDNKernel.init(C, 8, np.random.default_rng(3))
    new, g = em_torch.MDNOwn.start(ref, device), _groups()
    np.testing.assert_allclose(new.theta, ref.theta)
    for _ in range(12):
        lk = ref.log_transition_matrix(grid)
        np.testing.assert_allclose(new.log_transition_matrix(grid), lk, atol=1e-7)
        st = em.e_step_multi(grid, w, lk, g)
        ref, new = ref.m_step(st, grid), new.m_step(st, grid)
    np.testing.assert_allclose(new.theta, ref.theta, atol=1e-8)
    assert new.lr == ref.lr


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("C", [1, 8])
def test_the_mixture_follows_the_original_sweep_by_sweep(device, C):
    grid, w = make_grid(8.0, 201)
    ref, g = MixtureInnovationKernel.init(C, rho=0.3, var=0.8, rng=np.random.default_rng(2)), _groups()
    new = em_torch.MixtureTorch.start(ref, device)
    for _ in range(40):
        lk = ref.log_transition_matrix(grid)
        np.testing.assert_allclose(new.log_transition_matrix(grid), lk, rtol=1e-8, atol=1e-8)
        st = em.e_step_multi(grid, w, lk, g)
        ref, new = ref.m_step(st, grid), new.m_step(st, grid)
        assert (new.inner_sweeps, new.inner_converged) == (ref.inner_sweeps, ref.inner_converged)
    np.testing.assert_allclose(new.theta, ref.theta, rtol=1e-8, atol=1e-9)
    assert type(new) is em_torch.MixtureTorch and new.name == ref.name


def test_a_rejected_step_halves_the_rate_as_in_the_original():
    grid, w = make_grid(8.0, 101)
    ref = MDNKernel.init(2, 8, np.random.default_rng(0), lr=50.0)
    new, g = em_torch.MDNOwn.start(ref), _groups()
    rates = []
    for _ in range(8):
        st = em.e_step_multi(grid, w, ref.log_transition_matrix(grid), g)
        ref, new = ref.m_step(st, grid), new.m_step(st, grid)
        rates.append(new.lr)
        assert new.lr == ref.lr
    assert min(rates) < 50.0


def test_the_mdn_with_the_shared_m_step_never_lowers_the_evidence():
    grid, w = make_grid(8.0, 101)
    k, g = em_torch.MDNShared.start(MDNKernel.init(3, 8, np.random.default_rng(1))), _groups()
    np.testing.assert_allclose(k.log_transition_matrix(grid), MDNKernel.init(3, 8, np.random.default_rng(1)).log_transition_matrix(grid), atol=1e-10)
    ev = []
    for _ in range(8):
        st = em.e_step_multi(grid, w, k.log_transition_matrix(grid), g)
        ev.append(st.log_evidence)
        k = k.m_step(st, grid)
    assert np.all(np.diff(ev) >= -1e-8) and ev[-1] > ev[0] + 1 and type(k) is em_torch.MDNShared and k.C == 3


def test_use_replaces_the_e_step_of_fit_em_and_puts_it_back():
    grid, w = make_grid(8.0, 101)
    g, starts = _groups(), (lambda: MixtureInnovationKernel.init(3, rho=0.3, var=0.8, rng=np.random.default_rng(0)),
                            lambda: NeuralEnergyKernel.init(8, 1, 8.0, fresh_on_reject=True))
    for start in starts:
        ref, tr = em.fit_em(start(), grid, w, g, n_iters=15, tol=1e-12)
        em_torch.use("cpu")
        try:
            new, tn = em.fit_em(start(), grid, w, g, n_iters=15, tol=1e-12)
        finally:
            em_torch.use(None)
        np.testing.assert_allclose(new.theta, ref.theta, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(tn.log_evidence, tr.log_evidence, rtol=1e-10)
    assert em.e_step_multi is em_torch._ORIGINAL
