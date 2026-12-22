"""BP on a grid that moves with the data: every site gets its own window.

The posterior of a_i cannot reach far outside the likelihood of its own observation, N(x_i; alpha a, delta), whose centre
is x_i / alpha and whose width is r = sqrt(delta) / alpha. So site i only needs points on

    [x_i / alpha - c r, x_i / alpha + c r]   cut to the global range [-A, A],

and N_l points there resolve it at EVERY noise level: the window shrinks with the noise. At large noise the window is the
whole range and this is the ordinary global grid. A global grid must keep its spacing below r, so its size grows as 1/r
and its cost as 1/r^2; the local grid's does not grow at all.

The price: the kernel is evaluated between the windows of neighbouring sites, once per link and sequence, instead of once
in total. The kernel must therefore be a function, log_k(out (Q, K), in (Q, J)) -> (Q, K, J), for Q links at once.
"""
from __future__ import annotations

import math

import torch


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


def posterior(log_k, X, alpha, delta, half_width: float, n: int, c: float = 7.0, log_mu=None):
    """(means (B, L), log evidence (B,)) of a batch of sequences on per-site windows."""
    B, L = X.shape
    g, w = windows(X, alpha, delta, half_width, n, c)
    al, de = (torch.as_tensor(v, dtype=X.dtype, device=X.device).expand(B)[:, None, None] for v in (alpha, delta))
    le = -0.5 * (X[..., None] - al * g) ** 2 / de
    shift = le.amax(-1)
    e = torch.exp(le - shift[..., None]) * w                                       # likelihood times weight
    lmu = -0.5 * g[:, 0] ** 2 - 0.5 * math.log(2 * math.pi) if log_mu is None else log_mu(g[:, 0])
    K = torch.exp(log_k(g[:, 1:].reshape(-1, n), g[:, :-1].reshape(-1, n))).reshape(B, L - 1, n, n)
    f = torch.empty(L, B, n, dtype=X.dtype, device=X.device)
    f[0], lz = torch.exp(lmu), 0.0
    for i in range(L - 1):
        out = torch.einsum("bkj,bj->bk", K[:, i], f[i] * e[:, i])
        m = (out * w[:, i + 1]).sum(-1)
        f[i + 1], lz = out / m[:, None], lz + torch.log(m)
    b = torch.ones(B, n, dtype=X.dtype, device=X.device)
    means = torch.empty_like(X)
    for i in range(L - 1, -1, -1):
        raw = f[i] * e[:, i] * b
        means[:, i] = (raw * g[:, i]).sum(-1) / raw.sum(-1)
        if i:
            out = torch.einsum("bkj,bk->bj", K[:, i - 1], b * e[:, i])
            b = out / (out * w[:, i - 1]).sum(-1)[:, None]
    tail = (f[-1] * e[:, -1]).sum(-1)
    ev = lz + torch.log(tail) + shift.sum(-1) - 0.5 * L * torch.log(2 * math.pi * de[:, 0, 0])
    return means, ev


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
