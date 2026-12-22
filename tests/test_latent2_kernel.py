"""markov_score.latent2_kernel: the (d, s2) M-step recovers a known Ka, EM is monotone and saves its ladder."""
from __future__ import annotations

import numpy as np

from markov_score.bp_grid import make_grid
from markov_score.kernels import MixtureInnovationKernel
from markov_score.latent2_kernel import Latent2Kernel, fit_latent2_em
from markov_score.utils import rng_for


def _kernel(d=0.6, s2=0.3):
    kc = MixtureInnovationKernel.init(2, rho=0.8, var=0.36, rng=np.random.default_rng(0))
    return Latent2Kernel(kc=kc, d=d, s2=s2)


def test_ka_m_step_recovers_d_and_s2():
    gc, wc = make_grid(6.0, 41)
    ga, wa = make_grid(6.0, 61)
    true = _kernel(d=0.55, s2=0.4)
    ka = np.exp(true.log_ka(gc, ga, wa))                                   # [k, j, i]
    w = np.exp(-0.5 * gc[:, None] ** 2 - 0.5 * ga[None, :] ** 2) * np.outer(wc, wa)   # mass of (c_j, a_i)
    xi_a = ka * wa[:, None, None] * w[None]
    got = _kernel(d=0.0, s2=1.0).m_step_ka(xi_a, gc, ga)
    assert abs(got.d - 0.55) < 1e-3 and abs(got.s2 - 0.4) / 0.4 < 1e-2


def test_s2_floor():
    gc, wc = make_grid(4.0, 21)
    ga, wa = make_grid(4.0, 21)
    xi_a = np.zeros((21, 21, 21))
    for j in range(21):
        for i in range(21):
            xi_a[i, j, i] = 1.0                                            # a' = a exactly, so d = 1 -> clipped, residual 0
    got = _kernel().m_step_ka(xi_a, gc, ga)
    assert got.d <= 0.99 and got.s2 >= 0.25 * (ga[1] - ga[0]) ** 2 - 1e-15


def test_em_monotone_and_ladder():
    gc, wc = make_grid(5.0, 21)
    ga, wa = make_grid(5.0, 25)
    rng = rng_for("test-latent2-em")
    c = np.zeros((40, 16)); a = np.zeros((40, 16))
    for t in range(1, 16):
        c[:, t] = 0.8 * c[:, t - 1] + 0.6 * rng.standard_normal(40)
        a[:, t] = 0.5 * a[:, t - 1] + 0.5 * c[:, t - 1] + 0.3 * rng.standard_normal(40)
    groups = [(0.9 * a[:20] + np.sqrt(0.19) * rng.standard_normal((20, 16)), 0.9, 0.19),
              (0.7 * a[20:] + np.sqrt(0.51) * rng.standard_normal((20, 16)), 0.7, 0.51)]
    saved, info = fit_latent2_em(_kernel(d=0.2, s2=0.5), (gc, wc, ga, wa), groups, {2, 5, 8})
    assert sorted(saved) == [2, 5, 8]
    tr = np.array(info["ll_trace"])
    assert len(tr) == 9 and np.all(np.diff(tr) >= -1e-12), tr
    assert tr[-1] > tr[0]
