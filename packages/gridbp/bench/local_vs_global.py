"""Error of the posterior mean against points per site, global grid vs per-site windows, as the noise shrinks.

Error unit: the DSM one, sqrt(mean (alpha^2 / delta) (m - m_ref)^2), the change in the predicted noise (which has unit
variance). Reference: per-site windows with 1601 points, checked against a 6401-point global grid where that resolves."""
import json
import sys

import numpy as np
import torch

from gridbp import engine, grids, local
from markov_score.priors import CombAR1, GaussianAR1, LaplaceAR1

A = 8.0


def kfun(prior):
    if isinstance(prior, GaussianAR1):
        v = 1 - prior.rho ** 2
        return lambda o, i: -0.5 * (o[:, :, None] - prior.rho * i[:, None, :]) ** 2 / v - 0.5 * np.log(2 * np.pi * v)
    b = np.sqrt((1 - prior.rho ** 2) / 2)
    return lambda o, i: -torch.abs(o[:, :, None] - prior.rho * i[:, None, :]) / b - np.log(2 * b)


def glob(k, X, al, de, n):
    G = grids.uniform(A, n)
    g = torch.tensor(G.points)[None]
    try:
        r = engine.estep(k(g, g), g, torch.tensor(G.weights), X[None], al, de, return_means=True, stats=False)
        return r.means[0]
    except FloatingPointError:
        return torch.full_like(X, float("nan"))


out = []
B, L = 24, 12
for name, prior in (("gauss", GaussianAR1(0.85)), ("laplace", LaplaceAR1(0.85))):
    k = kfun(prior)
    rng = np.random.default_rng(0)
    a = np.stack([prior.sample(rng, L) for _ in range(B)])
    z = rng.standard_normal(a.shape)
    for t in (1e-4, 1e-3, 1e-2, 0.05, 0.5, 2.0):
        al, de = np.exp(-t), 1 - np.exp(-2 * t)
        X = torch.tensor(al * a + np.sqrt(de) * z)
        ref = local.posterior(k, X, al, de, A, 801)[0]
        err = lambda m: float(torch.sqrt((al ** 2 / de * (m - ref) ** 2).mean()))  # noqa: E731
        row = dict(kernel=name, t=t, **{f"local{n}": err(local.posterior(k, X, al, de, A, n)[0]) for n in (17, 33, 65, 129)},
                   **{f"global{n}": err(glob(k, X, al, de, n)) for n in (101, 401, 801)})
        row["ref_check"] = err(glob(k, X, al, de, 1601))
        out.append(row)
        print(name, t, " ".join(f"{q}={v:.1e}" for q, v in row.items() if q not in ("kernel", "t")), flush=True)
if len(sys.argv) > 1:
    json.dump(out, open(sys.argv[1], "w"), indent=1)
