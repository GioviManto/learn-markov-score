"""One call from noisy sequences to a denoiser, with every setting chosen from the data.

    model = gridbp.fit_auto(X, alpha, delta)          # noisy training sequences and their noise
    a_hat = model.denoise(Y, alpha, delta)            # posterior means; model.score gives the score

What is chosen, and how:
    half-width and points of the training grid    from the data (grids.data_half_width, grids.start_points), then doubled
                                                  until the held-out answer stops moving
    kernel family, its size, number of EM steps   the highest evidence of held-out sequences among `candidates`, by
                                                  cross-validation: the folds and the final fit run as one stack
    order of the chain, with max_order=2          a neural correction that sees one more step back must beat the same correction
                                                  without it by two standard errors of held-out evidence (gridbp.order2)
    how to denoise                                per call: the training grid, widened when a sequence leaves its range;
                                                  per-site windows when the noise is too small for a shared grid
"""
from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass, field

import numpy as np
import torch

from gridbp import em, engine, families, grids, local, order2
from gridbp.checkpoint import Checkpoint

CANDIDATES = ("mixture1", "mixture4", "mixture8", "energy8", "energy16", "energy32")
LADDER = (10, 20, 40, 80, 160, 300, 600, 1200)


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"      # Apple's GPU has no float64, which exact BP needs


@dataclass
class AutoModel:
    family: object
    params: dict
    grid: grids.Grid
    device: str
    stationary: bool
    report: dict = field(repr=False, default_factory=dict)
    local_points: int = 65
    second: tuple | None = field(repr=False, default=None)      # (order2.Pair, parameters) when the chain is second order

    @property
    def order(self) -> int:
        return 1 if self.second is None else 2

    def _tensors(self, G):
        return (torch.as_tensor(x[None], device=self.device) for x in (G.points, G.weights))

    def log_kernel(self, G=None):
        g, w = self._tensors(G or self.grid)
        return self.family.log_k(self.params, g, g, w), g, w

    def grid_for(self, Y, alpha, delta) -> grids.Grid:
        """The training grid, widened to cover the sequences at hand and refined to resolve their smallest noise. Only a sequence
        whose noise is small against the range can show a value outside it; a noisy one points far away without meaning it."""
        A, h = self.grid.half_width, self.grid.points[1] - self.grid.points[0]
        r = np.sqrt(delta) / alpha
        sharp = r <= A / 5
        if sharp.any():
            A = max(A, float((np.abs(Y[sharp]).max(1) / alpha[sharp] + 3 * r[sharp]).max()))
        if A == self.grid.half_width and r.min() >= h:
            return self.grid
        return grids.uniform(A, int(np.ceil(2 * A / min(h, float(r.min())) - 1e-9)) + 1 | 1)

    def denoise(self, Y, alpha, delta, *, method="auto", budget=2 * 2 ** 30):
        """E[a | y] for every site. `method`: 'global', 'local', or 'auto' (whichever needs fewer kernel evaluations and
        products for these noise levels)."""
        Y = np.atleast_2d(np.asarray(Y, float))
        B = len(Y)
        al, de = (np.broadcast_to(np.asarray(v, float), (B,)) for v in (alpha, delta))
        G = self.grid_for(Y, al, de)
        if self.second is not None:
            if method == "local":
                raise ValueError("per-site windows are first order only")
            return self._denoise_pairs(Y, al, de, G, budget)
        coarse = grids.uniform(G.half_width, int(np.ceil(2 * G.half_width / (self.grid.points[1] - self.grid.points[0]) - 1e-9)) + 1 | 1)
        if method == "auto":
            method = "local" if G.n > 2 * coarse.n else "global"
        Yt, at, dt = (torch.as_tensor(np.array(v), device=self.device) for v in (Y, al, de))
        if method == "global":
            lk, g, w = self.log_kernel(G)
            mu = em.Laws([self.stationary], g, w)(lk)
            chunk = engine.choose_seq_chunk(1, B, Y.shape[1], G.n, budget)
            return engine.posterior_mean(lk, g, w, Yt[None], at[None], dt[None], mu, seq_chunk=chunk)[0].cpu().numpy()
        lk, g, w = self.log_kernel(coarse)                          # the coarse grid carries the normaliser and the first-site law
        mu = em.Laws([self.stationary], g, w)(lk)
        k = local.kernel_function(self.family, self.params, coarse.points, coarse.weights)
        first = _interpolator(g[0], mu[0])
        out = [local.posterior(k, Yt[i:i + 32], at[i:i + 32], dt[i:i + 32], G.half_width, self.local_points, log_mu=first)[0]
               for i in range(0, B, 32)]
        return torch.cat(out).cpu().numpy()

    def pair_tables(self, G, second=None):
        """(log K1, log K2, grid, weights, first-site law) of the second-order kernel on a grid."""
        fam, p = second or self.second
        g, w = self._tensors(G)
        lk1 = fam.first_log_k(p, g, w)
        return lk1, order2.table(fam, p, g, w), g, w, em.Laws([self.stationary], g, w)(lk1)

    def _denoise_pairs(self, Y, al, de, G, budget):
        lk1, lk2, g, w, mu = self.pair_tables(G)
        Yt, at, dt = (torch.as_tensor(np.array(v), device=self.device)[None] for v in (Y, al, de))
        chunk = order2.choose_seq_chunk(1, *Y.shape, G.n, budget)
        return order2.estep_chunked(lk1, lk2, g, w, Yt, at, dt, log_mu=mu, seq_chunk=chunk, return_means=True, stats=False).means[0].cpu().numpy()

    def score(self, Y, alpha, delta, **kw):
        """grad log p(y) = (alpha E[a | y] - y) / delta."""
        Y = np.atleast_2d(np.asarray(Y, float))
        al, de = (np.broadcast_to(np.asarray(v, float), (len(Y),))[:, None] for v in (alpha, delta))
        return (al * self.denoise(Y, alpha, delta, **kw) - Y) / de


def _interpolator(g, v):
    step = g[1] - g[0]

    def f(x):
        u = ((x - g[0]) / step).clamp(0, len(g) - 1 - 1e-9)
        i = u.long()
        return v[i] + (u - i) * (v[i + 1] - v[i])
    return f


def _at_the_floor(p, G) -> bool:
    """Is a mixture component that carries weight as narrow as the grid spacing?"""
    if "mu" not in p:
        return False
    s2, pi = (torch.exp(p["logs2"]), torch.softmax(p["logit"], 1)) if "logs2" in p else (p["s2"], p["pi"])
    return bool(((s2 <= 1.01 * (G.points[1] - G.points[0]) ** 2) & (pi > 1e-3)).any())


def _plain_set(X, al, de):
    """A validation set read only through its evidence (eps unknown, so zeros)."""
    return em.ScoreSet(X, al, de, de, np.zeros_like(X), np.zeros(len(X), int))


def _folds(name, X, al, de, parts, stationary, seed):
    K, probs = len(parts), []
    for k in range(K + 1):
        out = parts[k] if k < K else parts[0][:1]                       # the last fit's own score is never read
        t = np.setdiff1d(np.arange(len(X)), out) if k < K else np.arange(len(X))
        val = _plain_set(X[out], al[out], de[out])
        probs.append(em.Problem((name, k), X[t], al[t], de[t], val, val, seed, stationary=stationary))
    return probs


def _cross_validate(name, X, al, de, G, parts, ladder, patience, stationary, seed, device, budget, keep):
    """One stack of K + 1 fits: K that each leave one part out, and one on everything. The parts choose the number of EM
    iterations; the last fit, stopped there, is the kernel. Returns (family, fold and final parameters, summary)."""
    K, size = len(parts), np.array([len(p) for p in parts], float)
    probs = _folds(name, X, al, de, parts, stationary, seed)
    pooled = lambda ev: (ev[:, :K] * size).sum(1) / size.sum()          # noqa: E731  mean log-density per held-out site
    fam, key = families.make(name, G.half_width), ("fit", name, G.n)
    if keep.get(key):
        p, info = keep.get(key)
        return fam, {k: v.to(device) for k, v in p.items()}, info, probs, pooled
    g, w = (torch.as_tensor(np.tile(x, (K + 1, 1)), device=device) for x in (G.points, G.weights))
    f = em.fit(fam, probs, g, w, ladder, budget=budget, stop=lambda ev: len(ev) - 1 - int(np.nanargmax(pooled(ev))) >= patience)
    ev = pooled(f.val_ev)
    r = int(np.nanargmax(ev))
    p = f.params_at([r] * (K + 1), device)
    info = dict(family=name, cv_evidence=float(ev[r]), em_steps=int(f.ladder[r]), n_params=fam.n_params, seconds=f.seconds)
    keep.put(key, ({k: v.cpu() for k, v in p.items()}, info))
    return fam, p, info, probs, pooled


def fit_auto(X, alpha, delta, *, candidates=CANDIDATES, ladder=LADDER, folds=5, patience=3, stationary=False, grid=None, tol=1e-3,
             max_points=801, max_order=1, device=None, budget=None, seed=0, checkpoint=None) -> AutoModel:
    """`alpha`, `delta`: one number, or one per sequence (delta: the total noise variance of the sequence). `max_order=2` also asks
    whether the chain remembers two steps; it costs (points)^3 per site, so keep the grid near a hundred points if you can.
    `checkpoint`: a file (or a checkpoint.Checkpoint) that keeps the finished parts, so that an interrupted call can be repeated."""
    X = np.atleast_2d(np.asarray(X, float))
    n = len(X)
    if n < 5 or X.shape[1] < 2 or not np.isfinite(X).all():
        raise ValueError("fit_auto needs at least 5 finite sequences of at least 2 sites")
    al, de = (np.array(np.broadcast_to(np.asarray(v, float), (n,))) for v in (alpha, delta))
    if (al <= 0).any() or (de <= 0).any():
        raise ValueError("alpha and delta must be positive")
    device = str(device or default_device())
    budget = budget or (0.5 * torch.cuda.mem_get_info()[0] if device.startswith("cuda") else 1.0 * 2 ** 30)
    # folds balanced in noise: sort by noise level, deal the sequences out in shuffled groups of K
    K, rng = min(folds, n), np.random.default_rng(seed)
    order = np.lexsort((rng.random(n), de / al ** 2))
    keep = checkpoint if isinstance(checkpoint, Checkpoint) else Checkpoint(checkpoint)
    setup = repr((candidates, ladder, folds, patience, stationary, grid and (grid.half_width, grid.n), tol, max_points, max_order, seed))
    of = hashlib.sha256(b"".join(v.tobytes() for v in (X, al, de)) + setup.encode()).hexdigest()
    if keep.get("of") not in (None, of):
        raise ValueError(f"{keep.path} belongs to other data or other settings")
    keep.kept["of"] = of
    label = np.concatenate([rng.permutation(K) for _ in range(-(-n // K))])[:n]
    parts = [np.sort(order[label == k]) for k in range(K)]
    A = grids.data_half_width(X, al, de)
    G = grid or grids.uniform(A, grids.start_points(A, X, al, de))

    trace, last = [], None
    while True:
        fits = [_cross_validate(name, X, al, de, G, parts, ladder, patience, stationary, seed, device, budget, keep) for name in candidates]
        fam, p, info, probs, pooled = max(fits, key=lambda x: x[2]["cv_evidence"])
        held = [q.val for q in probs[:-1]]
        finer = grids.uniform(G.half_width, 2 * G.n - 1)
        g, w = (torch.as_tensor(np.tile(x, (len(held), 1)), device=device) for x in (finer.points, finer.weights))
        lk = fam.log_k({k: v[:-1] for k, v in p.items()}, g, g, w)
        again = em.score(lk, g, w, em.Laws([stationary] * len(held), g, w)(lk), held, budget)["ev"]
        gap = abs(float(pooled(again[None])[0]) - info["cv_evidence"])
        gain, last = float("inf") if last is None else info["cv_evidence"] - last, info["cv_evidence"]
        held_back = _at_the_floor(p, G)                                 # a component as narrow as the grid allows: would a finer one pay?
        settled = gap <= tol and not (held_back and gain > tol)
        trace.append(dict(points=G.n, gap=gap, best=info["family"], evidence=info["cv_evidence"], held_back=held_back))
        if grid is not None or settled or finer.n > max_points:
            break
        G = finer
    if grid is None and not settled:
        warnings.warn(f"the answer still depends on the grid at {G.n} points (held-out evidence moves by {gap:.1e} per site on a finer one); "
                      f"raise max_points or leave out the narrowest family", stacklevel=2)
    report = dict(chosen=info, candidates=[f[2] for f in fits], grid_trace=trace, grid_settled=settled)
    model = AutoModel(fam, {k: v[-1:] for k, v in p.items()}, G, device, stationary, report)
    if max_order >= 2:
        g, w = (torch.as_tensor(x[None], device=device) for x in (G.points, G.weights))
        order, pair, p2, report["order"] = order2.choose_order(fam, p, probs[:-1], probs[-1], g, w, patience=patience, budget=budget, checkpoint=keep)
        report["order"].update(order=order, fitted=(pair, p2))
        model.second = (pair, p2) if order == 2 else None
    return model
