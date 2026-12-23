"""EM for many (dataset, seed, start) problems of one kernel family, stacked on one device.

    problems -> Stack (padded tensors) -> fit(): E-step, M-step, validation at a ladder of iterations -> Fit

Two validation numbers are kept at every rung, both from the same BP pass over the validation sequences: the denoising
loss (DSM) and the held-out evidence, the mean log-density per site the kernel gives those noisy sequences. Either can
choose the stopping point, the capacity and the family; neither needs clean data's true kernel.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from gridbp.engine import choose_seq_chunk, estep_chunked
from gridbp.mstep import GEMState, gem_step


@dataclass
class ScoreSet:
    """Noisy sequences whose noise is known. Y = alpha W + sqrt(delta) eps, where W may itself carry measurement noise of
    standard deviation s, so BP sees the emission variance v = alpha^2 s^2 + delta."""
    Y: np.ndarray
    alpha: np.ndarray
    delta: np.ndarray
    var: np.ndarray
    eps: np.ndarray
    level: np.ndarray           # index of the noise level of each sequence

    @classmethod
    def build(cls, W, sigma, levels, eps_by_level):
        S = np.broadcast_to(np.asarray(sigma, float), (len(W),))
        al, de = zip(*levels)
        n = len(W)
        A, D = np.repeat(al, n), np.repeat(de, n)
        E = np.concatenate([eps_by_level[i] for i in range(len(levels))])
        W_, S_ = np.tile(W, (len(levels), 1)), np.tile(S, len(levels))
        return cls(A[:, None] * W_ + np.sqrt(D)[:, None] * E, A, D, A ** 2 * S_ ** 2 + D, E, np.repeat(np.arange(len(levels)), n))


@dataclass
class Problem:
    key: tuple
    X: np.ndarray               # (n, L) training sequences
    alpha: np.ndarray           # (n,)
    var: np.ndarray             # (n,) emission variance
    val: ScoreSet
    test: ScoreSet
    seed: int                   # start of the family
    rho0: float = 0.3
    var0: float = 0.8
    stationary: bool = False    # first-site law: the kernel's own invariant law instead of N(0, 1)


def _pad(arrays, fill, device):
    n = max(len(a) for a in arrays)
    out = np.full((len(arrays), n) + arrays[0].shape[1:], fill, dtype=float)
    for i, a in enumerate(arrays):
        out[i, : len(a)] = a
    return torch.as_tensor(out, device=device)


def _mask(arrays, device):
    n = max(len(a) for a in arrays)
    return torch.as_tensor(np.stack([(np.arange(n) < len(a)).astype(float) for a in arrays]), device=device)


def stationary_density(log_K, w, start, restart=1e-10, polish=20):
    """The long-run law of every kernel of the stack, started from the density `start`, by one linear solve.

    Columns are first made to sum to one on the grid. With probability `restart` per step the chain begins again from `start`: a
    unique answer even when the line splits into parts that never meet, and a change of about restart / (1 - second eigenvalue)
    otherwise. The few power steps after the solve make the far tails accurate relative to themselves."""
    P = torch.exp(log_K) * w[:, :, None]
    P = P / P.sum(1, keepdim=True).clamp_min(1e-300)
    first = start * w
    first = first / first.sum(-1, keepdim=True)
    eye = torch.eye(w.shape[1], dtype=w.dtype, device=w.device)
    m = torch.linalg.solve_ex(eye - (1 - restart) * P, restart * first[..., None])[0].clamp_min(0)       # _ex: a broken fit gives nan, no error
    m = m / m.sum(1, keepdim=True)
    for _ in range(polish):
        m = torch.bmm(P, m)
    return m[..., 0] / w


class Laws:
    """First-site laws of a stack: standard normal, or the kernel's own stationary law."""

    def __init__(self, stationary, g, w):
        self.s = torch.as_tensor(np.asarray(stationary, bool), device=g.device)
        self.normal, self.w = -0.5 * g ** 2 - 0.5 * math.log(2 * math.pi), w

    def __call__(self, log_K):
        if not bool(self.s.any()):
            return self.normal
        out, on = self.normal.clone(), torch.nonzero(self.s)[:, 0]
        out[on] = torch.log(stationary_density(log_K[on], self.w[on], torch.exp(self.normal[on])).clamp_min(1e-300))
        return out


def score(log_K, g, w, log_mu, sets, budget, *, keep=False, best=None):
    """DSM per level, their mean and the evidence per site, for F kernels each on its own ScoreSet. `best`: one (S, L) array
    per fit, the exact denoiser's predictions; the excess loss is then the mean squared distance to them, free of the noise
    that a difference of two DSM losses carries (None entries give nan)."""
    dev = g.device
    Y, al, de, va = (_pad([getattr(s, k) for s in sets], f, dev) for k, f in (("Y", 0.0), ("alpha", 1.0), ("delta", 1.0), ("var", 1.0)))
    E, lev, m = _pad([s.eps for s in sets], 0.0, dev), _pad([s.level for s in sets], -1, dev), _mask([s.Y for s in sets], dev)
    F, S, L = Y.shape
    r = estep_chunked(log_K, g, w, Y, al, va, m, log_mu, return_means=True, stats=False, check=False,
                      seq_chunk=choose_seq_chunk(F, S, L, g.shape[1], budget))
    pred = torch.sqrt(de)[..., None] * (Y - al[..., None] * r.means) / va[..., None]
    loss = ((E - pred) ** 2).mean(-1)                                               # (F, S)
    n_lev = int(lev.max().item()) + 1
    per = torch.stack([(loss * (lev == j)).sum(1) / (lev == j).sum(1) for j in range(n_lev)], 1)
    dsm, ev = per.mean(1), (m * r.per_seq).sum(1) / (m.sum(1) * L)
    evl = torch.stack([(r.per_seq * (lev == j)).sum(1) / ((lev == j).sum(1) * L) for j in range(n_lev)], 1)
    bad = ~torch.isfinite(dsm)                                                      # BP lost all mass somewhere
    out = dict(dsm=torch.where(bad, math.inf, dsm).cpu().numpy(), ev=torch.where(torch.isfinite(ev), ev, -math.inf).cpu().numpy(),
               per_level=torch.where(torch.isfinite(per), per, math.inf).cpu().numpy(), ev_level=torch.where(torch.isfinite(evl), evl, -math.inf).cpu().numpy())
    if best is not None:
        zero = [np.zeros_like(x.eps) if b is None else b for b, x in zip(best, sets)]
        gap = ((pred - _pad(zero, 0.0, dev)) ** 2).mean(-1)
        ex = torch.stack([(gap * (lev == j)).sum(1) / (lev == j).sum(1) for j in range(n_lev)], 1).mean(1).cpu().numpy()
        out["excess"] = np.array([x if b is not None and np.isfinite(x) else np.nan for x, b in zip(ex, best)])
    if keep:
        out.update(pred=pred.cpu().numpy(), per_seq=r.per_seq.cpu().numpy())
    return out


@dataclass
class Fit:
    ladder: list
    val_dsm: np.ndarray                  # (rungs, F)
    val_ev: np.ndarray
    train_ev: np.ndarray                 # per edge
    saved: list = field(repr=False)      # params at every rung, on the CPU
    seconds: float = 0.0
    val: dict = field(repr=False, default_factory=dict)     # per_level and ev_level, each (rungs, F, levels)

    def pick(self, by="dsm"):
        return np.nanargmin(self.val_dsm, 0) if by == "dsm" else np.nanargmax(self.val_ev, 0)

    def params_at(self, rung, device="cpu"):
        return {k: torch.stack([self.saved[r][k][f] for f, r in enumerate(rung)]).to(device) for k in self.saved[0]}


def fit(family, problems, g, w, ladder, *, budget=8 * 2 ** 30, params=None, lr=1e-2, schedule=None, regrid=None, check=False, stop=None):
    """Stacked EM. `ladder`: iterations at which the kernel is saved and validated. `schedule`: [(start_iter, n_points)],
    a grid that is refined during the fit, with `regrid(n_points) -> (g, w)` giving the stack's grids at that size;
    validation always uses the grid passed in as (g, w). `stop(val) -> bool` ends the fit early; val: what `score` returned at the rungs
    so far, stacked."""
    import time
    t0 = time.perf_counter()
    dev = g.device
    X, al, va = _pad([p.X for p in problems], 0.0, dev), _pad([p.alpha for p in problems], 1.0, dev), _pad([p.var for p in problems], 1.0, dev)
    m = _mask([p.X for p in problems], dev)
    F, n, L = X.shape
    params = family.init([p.seed for p in problems], dev, rho=[p.rho0 for p in problems], var=[p.var0 for p in problems]) \
        if params is None else params
    st = None if family.closed_form else GEMState.fresh(params, lr)
    laws, stat = {}, [p.stationary for p in problems]
    gg, ww, tag = g, w, "full"
    laws[tag] = laws_full = Laws(stat, g, w)
    out, val = dict(tr=[], saved=[]), []
    stacked = lambda: {k: np.stack([v[k] for v in val]) for k in val[0]}                 # noqa: E731
    rungs, plan, safe = set(ladder), dict(schedule or []), False
    for it in range(max(ladder) + 1):
        if it in plan:
            tag = plan[it]
            gg, ww = regrid(tag)
            laws[tag] = Laws(stat, gg, ww)
        lk = family.log_k(params, gg, gg, ww)
        r = estep_chunked(lk, gg, ww, X, al, va, m, laws[tag](lk), check=check, seq_chunk=choose_seq_chunk(F, n, L, gg.shape[1], budget),
                          safe=safe and it % 25 > 0)                         # data with spikes: straight to the safe pass, looking again now and then
        safe = r.safe
        if it in rungs:
            lkv = lk if gg is g else family.log_k(params, g, g, w)
            val.append(score(lkv, g, w, laws_full(lkv), [p.val for p in problems], budget))
            out["tr"].append((r.log_ev / r.n_edges).cpu().numpy())
            out["saved"].append({k: x.cpu().clone() for k, x in params.items()})
            if stop is not None and stop(stacked()):
                break
        if it < max(ladder):
            if family.closed_form:
                params = family.m_step(params, r.xi, gg)
            else:
                params, st = gem_step(family, params, st, r.xi, r.n_edges, gg, ww, log_k0=lk)
    v = stacked()
    return Fit(sorted(rungs)[: len(val)], v["dsm"], v["ev"], np.stack(out["tr"]), out["saved"], time.perf_counter() - t0, v)
