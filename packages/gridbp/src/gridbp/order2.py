"""Second-order chains: K(a_i | a_{i-1}, a_{i-2}), exactly, on the same grid.

The pair (a_{i-1}, a_i) is a first-order chain, so BP works on messages over pairs. A step costs N^3 per sequence instead of N^2:
nothing for a GPU at N near 100, where the first-order E-step leaves it mostly idle.

The kernel is a fitted first-order one, frozen, times a neural correction that also sees a_{i-2},

    K(c | b, a) proportional to K1(c | b) exp(-E(c, b, a)),

and starts at E = 0. The first edge has no a_{i-2} and keeps K1. A correction can also help by repairing K1, so `choose_order` fits
a control beside it: the same network from the same start with a_{i-2} switched off. The chain is called second order when the
held-out evidence of the first exceeds the control's by more than two standard errors, sequence by sequence.

Shapes as in `engine`, with K2 (F, N, N * N): out c, then the pair (b, a) flattened as b * N + a.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from gridbp import em
from gridbp.engine import EStepResult, _as_fit_tensor, _unit, split_rows
from gridbp.families import _normalise
from gridbp.mstep import GEMState, gem_step


def estep(log_K1, log_K2, g, w, X, alpha, delta, mask=None, log_mu=None, *, return_means=False, stats=True) -> EStepResult:
    """xi (F, N, N * N): expected triples (a_i, a_{i-1}, a_{i-2}), i >= 3, summed over sequences and sites."""
    F, N = g.shape
    B, L = X.shape[1:]
    if L < 3:
        raise ValueError("a second-order chain needs at least three sites")
    a, d = _as_fit_tensor(alpha, F, B, X), _as_fit_tensor(delta, F, B, X)
    m = torch.ones(F, B, dtype=X.dtype, device=X.device) if mask is None else mask
    lmu = -0.5 * g ** 2 - 0.5 * math.log(2 * math.pi) if log_mu is None else log_mu
    ell = X[:, :, :, None] - a[:, :, None, None] * g[:, None, None, :]
    ell.square_().mul_(-0.5).div_(d[:, :, None, None])
    K1, into1 = split_rows(log_K1)                                                      # as in `engine`: row scales join the likelihoods
    K, into = split_rows(log_K2)
    ell[:, :, 0] += lmu[:, None]
    ell[:, :, 1] += into1[:, None]
    ell[:, :, 2:] += into[:, None, None]
    shift = ell.amax(3)
    ell = ell.sub_(shift[..., None]).exp_().permute(2, 0, 3, 1)                         # (L, F, N, B)
    K = K.reshape(F, N, N, N).transpose(1, 2).reshape(F * N, N, N)       # one (c, a) matrix per (fit, b)
    KT = K.transpose(1, 2)
    wb, wa = w[:, :, None, None], w[:, None, :, None]                                   # over (F, b, a, B)
    ww = wb * wa
    fwd = torch.empty(L - 1, F, N, N, B, dtype=X.dtype, device=X.device)                # density of (b, a) before b's own likelihood
    f = K1[..., None] * ell[0][:, None]
    mass = [(f * ww).sum((1, 2))]
    fwd[0] = f / mass[0][:, None, None]
    scale = 0.0
    for i in range(1, L - 1):
        seen, c = _unit(fwd[i - 1] * ell[i][:, :, None], (1, 2))                         # as in `engine`: no product of two small factors
        out = torch.bmm(K, (seen * wa).reshape(F * N, N, B)).reshape(F, N, N, B).transpose(1, 2)
        scale = scale + torch.log(c[:, 0, 0])
        mass.append((out * ww).sum((1, 2)))
        fwd[i] = out / mass[-1][:, None, None]
    means = torch.empty(F, B, L, dtype=X.dtype, device=X.device) if return_means else None
    C = torch.zeros(F * N, N, N, dtype=X.dtype, device=X.device) if stats else None
    bwd = torch.ones(F, N, N, B, dtype=X.dtype, device=X.device)
    for i in range(L - 2, -1, -1):                                                      # pair (b, a) = (site i + 1, site i)
        if return_means:
            post = _unit(fwd[i] * ell[i + 1][:, :, None], (1, 2))[0] * bwd * ww
            z = post.sum((1, 2))
            means[:, :, i + 1] = (post.sum(2) * g[:, :, None]).sum(1) / z
            if i == 0:
                means[:, :, 0] = (post.sum(1) * g[:, :, None]).sum(1) / z
        if i == 0:
            break
        G = _unit(bwd * ell[i + 1][:, :, None], (1, 2))[0] * wb                                           # (c, b)
        if stats:
            part = (G * wa * fwd[i]).sum((1, 2))                                        # mass[i] divides the other factor, as in `engine`
            left = (G * (m / part)[:, None, None]).transpose(1, 2).reshape(F * N, N, B)
            right = (_unit(fwd[i - 1] * ell[i][:, :, None], (1, 2))[0] * ww / mass[i][:, None, None]).reshape(F * N, N, B)
            C += torch.bmm(left, right.transpose(1, 2))
        bwd = torch.bmm(KT, G.transpose(1, 2).reshape(F * N, N, B)).reshape(F, N, N, B)
        bwd /= (bwd * ww).sum((1, 2), keepdim=True)
    tail = (fwd[-1] * ell[-1][:, :, None] * ww).sum((1, 2))
    per = torch.log(torch.stack(mass)).sum(0) + scale + torch.log(tail) + shift.sum(-1) - 0.5 * L * torch.log(2 * math.pi * d)
    xi = (C * K).reshape(F, N, N, N).transpose(1, 2).reshape(F, N, N * N) if stats else None
    return EStepResult(xi=xi, site1=None, log_ev=(m * per).sum(-1), n_edges=m.sum(-1) * (L - 2), means=means, per_seq=per)


def choose_seq_chunk(F, B, L, N, budget) -> int:
    """The messages, the likelihoods and about six temporaries of one pair of sites."""
    return int(max(1, min(B, (budget - 8 * 5 * F * N ** 3) // (8 * F * (N * N * (L + 6) + N * L)))))


def estep_chunked(log_K1, log_K2, g, w, X, alpha, delta, mask=None, log_mu=None, *, seq_chunk=None, **kw) -> EStepResult:
    F, B = X.shape[:2]
    a, d = _as_fit_tensor(alpha, F, B, X), _as_fit_tensor(delta, F, B, X)
    m = torch.ones(F, B, dtype=X.dtype, device=X.device) if mask is None else mask
    parts = []
    for s in range(0, B, seq_chunk or B):
        sl = slice(s, s + (seq_chunk or B))
        parts.append(estep(log_K1, log_K2, g, w, X[:, sl], a[:, sl], d[:, sl], m[:, sl], log_mu, **kw))
    cat = lambda k: None if getattr(parts[0], k) is None else torch.cat([getattr(p, k) for p in parts], 1)      # noqa: E731
    add = lambda k: None if getattr(parts[0], k) is None else sum(getattr(p, k) for p in parts)                 # noqa: E731
    return EStepResult(xi=add("xi"), site1=None, log_ev=add("log_ev"), n_edges=add("n_edges"), means=cat("means"), per_seq=cat("per_seq"))


@dataclass(frozen=True)
class Pair:
    """K1(c | b) exp(-E(c, b, a)) / Z(b, a). `g_in` carries flattened pair indices b * N + a, so that `mstep.gem_step` applies as it is.
    Parameters named first/... (K1's) and `see` (0: the control, blind to a) are frozen."""
    first: object
    hidden: int
    half_width: float
    closed_form = False

    @property
    def n_params(self):
        h = self.hidden
        return self.first.n_params + 4 * h + h * (h + 1) + h

    def init(self, seeds, first_params, device, see=None):
        rs = [np.random.default_rng([s, 2]) for s in seeds]
        h = self.hidden
        new = {"U1": [r.normal(size=(h, 3)) / math.sqrt(3) for r in rs], "c1": [r.normal(size=h) * 0.5 for r in rs],
               "U2": [r.normal(size=(h, h)) / math.sqrt(h) for r in rs], "c2": [np.zeros(h) for _ in rs], "U3": [np.zeros((1, h)) for _ in rs],
               "see": np.ones((len(rs), 1)) if see is None else np.asarray(see, float)[:, None]}
        return {**{f"first/{k}": v.clone().to(device) for k, v in first_params.items()},
                **{k: torch.as_tensor(np.stack(v), device=device) for k, v in new.items()}}

    def first_log_k(self, p, g, w):
        return self.first.log_k({k[6:]: v.detach() for k, v in p.items() if k.startswith("first/")}, g, g, w)

    def log_k(self, p, g_out, g_in, w_out):
        F, N = g_out.shape
        ix = g_in.long()
        s = 2.0 / self.half_width
        b, a = torch.gather(g_out, 1, ix // N) * s, torch.gather(g_out, 1, ix % N) * s * p["see"].detach()
        U = p["U1"]
        into = b[..., None] * U[:, None, :, 1] + a[..., None] * U[:, None, :, 2] + p["c1"][:, None, :]
        h = torch.nn.functional.silu(((g_out * s)[..., None] * U[:, None, :, 0])[:, :, None] + into[:, None]).reshape(F, -1, self.hidden)
        h = torch.nn.functional.silu(torch.baddbmm(p["c2"][:, None, :], h, p["U2"].transpose(1, 2)))
        e = torch.bmm(h, p["U3"].transpose(1, 2)).reshape(F, N, -1)
        base = torch.gather(self.first_log_k(p, g_out, w_out), 2, (ix // N)[:, None, :].expand(F, N, -1))
        return _normalise(base - e, w_out)


def choose_block(F, N, hidden, budget) -> int:
    """Columns (pairs) per pass of the network, whose autograd graph holds about eight (F, N, columns, hidden) arrays."""
    return int(max(1, budget // (8 * 8 * F * N * hidden)))


def table(fam, p, g, w, budget=8 * 2 ** 30):
    """log K2 on every pair of grid points, evaluated in blocks: (F, N, N * N)."""
    F, N = g.shape
    pairs = torch.arange(N * N, dtype=g.dtype, device=g.device).expand(F, -1)
    with torch.no_grad():
        return torch.cat([fam.log_k(p, g, x, w) for x in pairs.split(choose_block(F, N, fam.hidden, budget), 1)], 2)


def score(log_K1, log_K2, g, w, log_mu, sets, budget, *, keep=False):
    """As `em.score`: DSM per level, their mean, and the evidence per site."""
    dev = g.device
    Y, al, de, va = (em._pad([getattr(s, k) for s in sets], f, dev) for k, f in (("Y", 0.0), ("alpha", 1.0), ("delta", 1.0), ("var", 1.0)))
    E, lev, m = em._pad([s.eps for s in sets], 0.0, dev), em._pad([s.level for s in sets], -1, dev), em._mask([s.Y for s in sets], dev)
    F, S, L = Y.shape
    r = estep_chunked(log_K1, log_K2, g, w, Y, al, va, m, log_mu, return_means=True, stats=False, seq_chunk=choose_seq_chunk(F, S, L, g.shape[1], budget))
    pred = torch.sqrt(de)[..., None] * (Y - al[..., None] * r.means) / va[..., None]
    loss = ((E - pred) ** 2).mean(-1)
    per = torch.stack([(loss * (lev == j)).sum(1) / (lev == j).sum(1) for j in range(int(lev.max()) + 1)], 1)
    out = dict(dsm=per.mean(1).cpu().numpy(), ev=((m * r.per_seq).sum(1) / (m.sum(1) * L)).cpu().numpy(), per_level=per.cpu().numpy())
    if keep:
        out.update(pred=pred.cpu().numpy(), per_seq=r.per_seq.cpu().numpy())
    return out


def fit(first, first_params, problems, g, w, ladder, *, hidden=16, budget=8 * 2 ** 30, lr=1e-2, stop=None, tol=1e-15,
        see=None) -> em.Fit:
    """EM for the second-order kernel, started at a fitted first-order one. Rung 0 in `ladder` is the first-order kernel itself."""
    t0 = time.perf_counter()
    dev, (F, N) = g.device, g.shape
    fam = Pair(first, hidden, float(g.abs().max()))
    X, al, va = (em._pad([getattr(p, k) for p in problems], f, dev) for k, f in (("X", 0.0), ("alpha", 1.0), ("var", 1.0)))
    m = em._mask([p.X for p in problems], dev)
    params = fam.init([p.seed for p in problems], first_params, dev, see)
    lk1 = fam.first_log_k(params, g, w)
    mu = em.Laws([p.stationary for p in problems], g, w)(lk1)
    st, pairs = GEMState.fresh(params, lr), torch.arange(N * N, dtype=g.dtype, device=dev).expand(F, -1)
    chunk = choose_seq_chunk(F, X.shape[1], X.shape[2], N, budget)
    out, rungs = dict(dsm=[], ev=[], tr=[], saved=[]), sorted(ladder)
    for it in range(rungs[-1] + 1):
        with torch.no_grad():
            lk2 = table(fam, params, g, w, budget)
            r = estep_chunked(lk1, lk2, g, w, X, al, va, m, mu, seq_chunk=chunk)
        if it in rungs:
            v = score(lk1, lk2, g, w, mu, [p.val for p in problems], budget)
            for k, x in (("dsm", v["dsm"]), ("ev", v["ev"]), ("tr", (r.log_ev / r.n_edges).cpu().numpy()), ("saved", {k: x.cpu().clone() for k, x in params.items()})):
                out[k].append(x)
            if stop is not None and stop(np.stack(out["ev"])):
                break
        if it < rungs[-1]:
            on = torch.nonzero((r.xi.sum(1) / r.n_edges[:, None]).amax(0) > tol)[:, 0]     # pairs that carry any mass: a band round the diagonal
            params, st = gem_step(fam, params, st, r.xi[:, :, on], r.n_edges, g, w, log_k0=lk2[:, :, on], g_in=pairs[:, on],
                                  block=choose_block(F, N, hidden, budget))
    return em.Fit(rungs[: len(out["dsm"])], np.stack(out["dsm"]), np.stack(out["ev"]), np.stack(out["tr"]), out["saved"], time.perf_counter() - t0)


LADDER = (0, 10, 20, 40, 80, 160, 300)


def choose_order(first, first_params, fold_problems, all_problem, g, w, *, ladder=LADDER, hidden=16, patience=3, budget=8 * 2 ** 30, z=2.0):
    """`first_params`: K + 1 fitted first-order kernels, one per fold and one on all the data, as `auto` leaves them; g, w (1, N).
    Returns (order, Pair family, its parameters fitted on all the data, report)."""
    K, dev = len(fold_problems), g.device
    pick = list(range(K)) * 2 + [K]                                        # K second-order fits, K controls, one on all the data
    probs = [(list(fold_problems) + [all_problem])[i] for i in pick]
    p1 = {k: v[pick] for k, v in first_params.items()}
    see = [1.0] * K + [0.0] * K + [1.0]
    size = np.array([len(q.val.Y) for q in fold_problems], float)
    pooled = lambda ev: np.stack([(ev[:, :K] * size).sum(1), (ev[:, K:2 * K] * size).sum(1)], 1) / size.sum()       # noqa: E731
    G, W = g.expand(len(pick), -1), w.expand(len(pick), -1)
    f = fit(first, p1, probs, G, W, ladder, hidden=hidden, budget=budget, see=see,
            stop=lambda ev: len(ev) - 1 - int(np.argmax(pooled(ev), 0).max()) >= patience)
    r2, r1 = np.argmax(pooled(f.val_ev), 0)
    p = f.params_at([r2] * K + [r1] * K + [r2], dev)
    fam = Pair(first, hidden, float(g.abs().max()))
    lk1, mu_s = fam.first_log_k(p, G, W), [q.stationary for q in probs]
    v = score(lk1, table(fam, p, G, W, budget), G, W, em.Laws(mu_s, G, W)(lk1), [q.val for q in probs], budget, keep=True)
    d = np.concatenate([v["per_seq"][k, : int(size[k])] - v["per_seq"][K + k, : int(size[k])] for k in range(K)]) / probs[0].X.shape[1]
    gain, se = float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))
    report = dict(gain_per_site=gain, se=se, em_steps=int(f.ladder[r2]), control_steps=int(f.ladder[r1]), seconds=f.seconds,
                  first_evidence=float(pooled(f.val_ev)[0, 0]), second_evidence=float(pooled(f.val_ev)[r2, 0]), control_evidence=float(pooled(f.val_ev)[r1, 1]))
    return (2 if gain > z * se else 1), fam, {k: x[-1:] for k, x in p.items()}, report
