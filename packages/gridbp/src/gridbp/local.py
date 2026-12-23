"""BP on a grid that moves with the data: every site gets its own window.

The posterior of a_i cannot reach far outside the likelihood of its own observation, N(x_i; alpha a, delta), whose centre
is x_i / alpha and whose width is r = sqrt(delta) / alpha. So site i only needs points on

    [x_i / alpha - c r, x_i / alpha + c r]   cut to the global range [-A, A],

and N_l points there resolve it at EVERY noise level: the window shrinks with the noise. At large noise the window is the
whole range and this is the ordinary global grid. The bound assumes the kernel does not pull the other way: a jump the kernel
finds nearly impossible can move the posterior out of the window, so sequences with mass at a window's edge are run again
with windows twice as wide and as many more points. A global grid must keep its spacing below r, so its size grows as 1/r
and its cost as 1/r^2; the local grid's does not grow at all.

The price: the kernel is evaluated between the windows of neighbouring sites, once per link and sequence, instead of once
in total. The kernel must therefore be a function, log_k(out (Q, K), in (Q, J)) -> (Q, K, J), for Q links at once.
"""
from __future__ import annotations

import math

import torch

from gridbp.engine import split_rows


def windows(X, alpha, delta, half_width: float, n: int, c: float = 7.0):
    """(B, L, n) points and trapezoid weights."""
    al, de = (torch.as_tensor(v, dtype=X.dtype, device=X.device).expand(X.shape[0])[:, None] for v in (alpha, delta))
    r = c * torch.sqrt(de) / al
    mid = (X / al).clamp(-half_width, half_width)
    lo, hi = (mid - r).clamp_min(-half_width), (mid + r).clamp_max(half_width)
    s = torch.linspace(0.0, 1.0, n, dtype=X.dtype, device=X.device)
    g = lo[..., None] + (hi - lo)[..., None] * s
    w = ((hi - lo) / (n - 1))[..., None].expand_as(g).clone()
    w[..., 0] *= 0.5
    w[..., -1] *= 0.5
    return g, w


def posterior(log_k, X, alpha, delta, half_width: float, n: int, c: float = 7.0, log_mu=None, *, edge_tol: float = 1e-8, widen: int = 4):
    """(means (B, L), log evidence (B,)) of a batch of sequences on per-site windows. A sequence whose posterior density at a
    cut edge exceeds `edge_tol` of its peak is redone with wider windows, up to `widen` times."""
    al, de = (torch.as_tensor(v, dtype=X.dtype, device=X.device).expand(X.shape[0]) for v in (alpha, delta))
    means, ev, edge = _posterior(log_k, X, al, de, half_width, n, c, log_mu)
    for _ in range(widen):
        bad = torch.nonzero(~(edge <= edge_tol))[:, 0]
        if not len(bad):
            break
        c, n = 2 * c, 2 * n - 1
        parts = [_posterior(log_k, X[i], al[i], de[i], half_width, n, c, log_mu) for i in bad.split(max(1, 32 * 65 ** 2 // n ** 2))]
        means, ev, edge = means.clone(), ev.clone(), edge.clone()
        means[bad], ev[bad], edge[bad] = (torch.cat(x) for x in zip(*parts))
    return means, ev


def _posterior(log_k, X, alpha, delta, half_width, n, c, log_mu):
    B, L = X.shape
    g, w = windows(X, alpha, delta, half_width, n, c)
    al, de = (torch.as_tensor(v, dtype=X.dtype, device=X.device).expand(B)[:, None, None] for v in (alpha, delta))
    le = -0.5 * (X[..., None] - al * g) ** 2 / de
    lmu = -0.5 * g[:, 0] ** 2 - 0.5 * math.log(2 * math.pi) if log_mu is None else log_mu(g[:, 0])
    K, into = split_rows(log_k(g[:, 1:].reshape(-1, n), g[:, :-1].reshape(-1, n)))
    K = K.reshape(B, L - 1, n, n)
    le[:, 0] += lmu
    le[:, 1:] += into.reshape(B, L - 1, n)
    shift = le.amax(-1)
    e = torch.exp(le - shift[..., None]) * w                                       # likelihood times weight
    f = torch.empty(L, B, n, dtype=X.dtype, device=X.device)
    f[0], lz = 1.0, 0.0
    for i in range(L - 1):
        out = torch.einsum("bkj,bj->bk", K[:, i], f[i] * e[:, i])
        m = (out * w[:, i + 1]).sum(-1)
        f[i + 1], lz = out / m[:, None], lz + torch.log(m)
    b = torch.ones(B, n, dtype=X.dtype, device=X.device)
    means, edge = torch.empty_like(X), torch.zeros(B, dtype=X.dtype, device=X.device)
    for i in range(L - 1, -1, -1):
        raw = f[i] * e[:, i] * b
        dens = raw / w[:, i]
        cut = torch.stack([dens[:, 0] * (g[:, i, 0] > -half_width), dens[:, -1] * (g[:, i, -1] < half_width)]).amax(0)
        edge = torch.maximum(edge, torch.where(dens.amax(-1) > 0, cut / dens.amax(-1), torch.inf))
        means[:, i] = (raw * g[:, i]).sum(-1) / raw.sum(-1)
        if i:
            out = torch.einsum("bkj,bk->bj", K[:, i - 1], b * e[:, i])
            b = out / (out * w[:, i - 1]).sum(-1)[:, None]
    tail = (f[-1] * e[:, -1]).sum(-1)
    ev = lz + torch.log(tail) + shift.sum(-1) - 0.5 * L * torch.log(2 * math.pi * de[:, 0, 0])
    return means, ev, edge


def kernel_function(family, params, norm_grid, norm_weights, *, table: int = 4097):
    """Fit 0 of `params` as a function of two real numbers. Its normaliser Z(a) is the integral over `norm_grid`, tabulated
    on `table` points and read by linear interpolation (Z is as smooth in a as the kernel is)."""
    g = torch.as_tensor(norm_grid, dtype=torch.float64)
    w = torch.as_tensor(norm_weights, dtype=torch.float64)
    p = {k: v[:1] for k, v in params.items()}
    dev = next(iter(p.values())).device
    g, w = g.to(dev), w.to(dev)
    a = torch.linspace(float(g[0]), float(g[-1]), table, dtype=torch.float64, device=dev)
    ones = torch.ones(1, 1, dtype=torch.float64, device=dev)

    def raw(out, inn):                                # un-normalised score: normalise over a single unit-weight point set
        Q = out.shape[0]
        pq = {k: v.expand(Q, *v.shape[1:]) for k, v in p.items()}
        if hasattr(family, "score"):
            return family.score(pq, out, inn)
        return family.log_k(pq, out, inn, None)

    if not hasattr(family, "score"):                  # analytic density (the mixture): nothing to normalise
        return raw
    logz = torch.cat([torch.logsumexp(raw(g[None], part[None]) + torch.log(w)[None, :, None], 1)[0] for part in a.split(512)])
    del ones
    step = float(a[1] - a[0])

    def log_k(out, inn):
        u = ((inn - a[0]) / step).clamp(0, table - 1 - 1e-9)
        i = u.long()
        lz = logz[i] + (u - i) * (logz[i + 1] - logz[i])
        return raw(out, inn) - lz[:, None, :]

    return log_k
