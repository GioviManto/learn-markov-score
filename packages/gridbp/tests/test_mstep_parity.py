"""Batched M-steps against the project's per-fit ones, over several EM iterations."""
import numpy as np
import torch

from gridbp.engine import estep
from gridbp.families import Energy, Mixture, make
from gridbp.mstep import GEMState, gem_step
from markov_score.bp_grid import make_grid
from markov_score.em import e_step
from markov_score.energy_kernel import NeuralEnergyKernel
from markov_score.kernels import MixtureInnovationKernel


def _chains(B, L, seed):
    r = np.random.default_rng(seed)
    a = np.zeros((B, L)); a[:, 0] = r.standard_normal(B)
    for i in range(1, L):
        a[:, i] = 0.8 * a[:, i - 1] + 0.6 * r.laplace(size=B) / np.sqrt(2)
    return a


AL, DE = 0.9, 0.19


def _stack(F, B=40, L=8):
    return np.stack([AL * _chains(B, L, s) + np.sqrt(DE) * np.random.default_rng(100 + s).standard_normal((B, L)) for s in range(F)])


def test_energy_em_matches_reference_over_five_iterations():
    grid, w = make_grid(8.0, 101)
    X, F = _stack(3), 3
    seeds = [11, 12, 13]
    fam = Energy(8, 8.0)
    p = fam.init(seeds)
    g, wt = torch.tensor(grid).expand(F, -1), torch.tensor(w).expand(F, -1)
    st = GEMState.fresh(p, 1e-2)
    ref = [NeuralEnergyKernel.init(8, s, 8.0, fresh_on_reject=True) for s in seeds]
    for _ in range(5):
        lk = fam.log_k(p, g, g, wt)
        for f in range(F):
            np.testing.assert_allclose(lk[f].numpy(), ref[f].log_transition_matrix(grid), atol=1e-8)
        r = estep(lk, g, wt, torch.tensor(X), AL, DE)
        p, st = gem_step(fam, p, st, r.xi, r.n_edges, g, wt)
        ref = [k.m_step(e_step(grid, w, k.log_transition_matrix(grid), X[f], AL, DE), grid) for f, k in enumerate(ref)]
    np.testing.assert_allclose(st.lr.numpy(), [k.lr for k in ref], rtol=1e-12)
    assert fam.n_params == ref[0].n_params


def test_mixture_em_matches_reference_over_five_iterations():
    grid, w = make_grid(8.0, 101)
    X, F, C = _stack(2), 2, 4
    ref = [MixtureInnovationKernel.init(C, 0.3, 0.8, np.random.default_rng(s)) for s in range(F)]
    fam = Mixture(C)
    p = fam.init(range(F), s2=np.stack([k.s2 for k in ref]))
    p["mu"] = torch.tensor(np.stack([k.mu for k in ref]))
    g, wt = torch.tensor(grid).expand(F, -1), torch.tensor(w).expand(F, -1)
    for _ in range(5):
        r = estep(fam.log_k(p, g, g, wt), g, wt, torch.tensor(X), AL, DE)
        p = fam.m_step(p, r.xi, g)
        ref = [k.m_step(e_step(grid, w, k.log_transition_matrix(grid), X[f], AL, DE), grid) for f, k in enumerate(ref)]
    for f in range(F):
        np.testing.assert_allclose(p["rho"][f, 0].item(), ref[f].rho, rtol=1e-7)
        np.testing.assert_allclose(p["s2"][f].numpy(), ref[f].s2, rtol=1e-6)


def test_every_family_is_a_density_and_evidence_never_falls():
    grid, w = make_grid(7.0, 91)
    X, F = torch.tensor(_stack(2, B=24, L=6)), 2
    g, wt = torch.tensor(grid).expand(F, -1), torch.tensor(w).expand(F, -1)
    for name in ("energy8", "mdn3", "fourier6", "spline9", "tilt2x8", "mixture3"):
        fam = make(name, 7.0)
        p = fam.init([1, 2])
        assert sum(int(np.prod(v.shape[1:])) for v in p.values()) == fam.n_params, name
        st = None if fam.closed_form else GEMState.fresh(p, 1e-2)
        last = None
        for _ in range(6):
            lk = fam.log_k(p, g, g, wt)
            mass = (torch.exp(lk) * wt[:, :, None]).sum(1)[:, 20:-20]
            np.testing.assert_allclose(mass.numpy(), 1.0, atol=1e-3 if fam.closed_form else 1e-12, err_msg=name)
            r = estep(lk, g, wt, X, AL, DE)
            if last is not None:
                assert bool((r.log_ev >= last - 1e-7).all()), (name, last, r.log_ev)
            last = r.log_ev
            p, st = (fam.m_step(p, r.xi, g), None) if fam.closed_form else gem_step(fam, p, st, r.xi, r.n_edges, g, wt)
