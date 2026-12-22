import numpy as np
import torch

from gridbp import engine, grids, local
from gridbp.families import Energy, Mixture


def laplace_kernel(rho=0.85, b=None):
    b = np.sqrt((1 - rho ** 2) / 2) if b is None else b
    return lambda o, i: -torch.abs(o[:, :, None] - rho * i[:, None, :]) / b - np.log(2 * b)


def noisy_chain(t, B=64, L=16, seed=0, rho=0.85):
    r = np.random.default_rng(seed)
    a = np.zeros((B, L)); a[:, 0] = r.standard_normal(B)
    for i in range(1, L):
        a[:, i] = rho * a[:, i - 1] + r.laplace(scale=np.sqrt((1 - rho ** 2) / 2), size=B)
    al, de = np.exp(-t), 1 - np.exp(-2 * t)
    return torch.tensor(al * a + np.sqrt(de) * r.standard_normal(a.shape)), al, de


def global_means(kfun, X, al, de, A, n):
    G = grids.uniform(A, n)
    g = torch.tensor(G.points)[None]
    r = engine.estep(kfun(g, g), g, torch.tensor(G.weights), X[None], al, de, return_means=True, stats=False)
    return r.means[0], r.per_seq[0]


def test_local_windows_match_a_fine_global_grid():
    k = laplace_kernel()
    for t in (0.05, 0.5, 2.0):
        X, al, de = noisy_chain(t)
        ref, ev = global_means(k, X, al, de, 8.0, 3201)
        m, e = local.posterior(k, X, al, de, 8.0, 401)
        assert float((m - ref).abs().max()) < 2e-3, t
        assert float((e - ev).abs().max()) < 1e-2, t


def test_kernel_function_agrees_with_the_grid_kernel():
    G = grids.uniform(8.0, 401)
    g, w = torch.tensor(G.points)[None], torch.tensor(G.weights)[None]
    for fam in (Energy(8), Mixture(3)):
        p = fam.init([3])
        if "W3" in p:
            p["W3"] = p["W3"] + 0.3
        lk = local.kernel_function(fam, p, G.points, G.weights)(g, g)
        assert float((lk - fam.log_k(p, g, g, w)).abs().max()) < 1e-5


def test_half_width_covers_the_clean_values_and_convergence_stops():
    X, al, de = noisy_chain(0.05, B=256)
    A = grids.data_half_width(X.numpy(), al, de)
    assert 4.0 <= A <= 12.0
    n0 = grids.start_points(A, X.numpy(), al, de)
    assert abs(grids.step_sd(X.numpy(), al, de) - np.sqrt(1 - 0.85 ** 2)) < 0.06
    G, trace = grids.converge(lambda gr: global_means(laplace_kernel(), X, al, de, A, gr.n)[0].numpy(), A, n0, tol=1e-2)
    assert trace[-1][1] <= 1e-2 and G.n < 801
