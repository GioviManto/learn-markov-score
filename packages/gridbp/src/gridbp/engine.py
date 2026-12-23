"""Batched grid BP for many fits at once, in torch, on any device.

One forward-backward sweep handles F independent fits ("problems") side by side. Fit f has its
own grid (points g[f], trapezoid weights w[f]), its own transition matrix K[f] and its own
noisy sequences X[f]. Fits with fewer sequences are padded and the padding is switched off by
a per-sequence weight m[f, b] in {0, 1} (any non-negative weight works: it multiplies that
sequence's contribution to every statistic, its evidence included).

The recursion is `markov_score.em._e_step_chunk`'s, line for line: forward messages exclude
their own site's likelihood, every message is renormalised to unit trapezoid mass and the
discarded log-masses are kept for the evidence. Two changes, neither of which alters the
arithmetic of a single fit:

* the backward sweep accumulates the pairwise statistics as it goes, so the backward messages
  are never stored (memory L*F*B*N instead of 2*L*F*B*N);
* the pairwise partition of edge (i, i+1) reuses the forward product computed on the way in,
  (fwd_i ell_i w) @ K^T = mass_i * fwd_{i+1}, so it costs no extra matmul.

Shapes: N grid points, F fits, B sequences per fit (after padding), L sites.

    log_K  (F, N, N)   log K[f, out, in]
    grid   (F, N) or (N,)      weights (F, N) or (N,)
    X      (F, B, L)   alpha, delta (F, B) or scalars    mask (F, B) or None
    log_mu (F, N) or (N,) or None (standard normal on the grid)

Float64 by default (the project's exactness claims need it); float32 is accepted for timing
studies and flagged by the caller, never silently.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

LOG_2PI = math.log(2.0 * math.pi)
TINY = 1e-200                # a sum above this has lost nothing that a double could have kept (its lost terms are below 1e-308)
LOG_FLOOR = -690.0          # a transition e^-690 less likely than the best way into the same point counts as e^-690: no message can be all zeros


@dataclass
class EStepResult:
    """Per-fit sufficient statistics of one E-step.

    xi        (F, N, N) expected transition mass, xi[f, k, j] on u_j -> u_k, summed over edges.
    site1     (F, N)    expected posterior mass at site 1, summed over sequences.
    log_ev    (F,)      sum over (weighted) sequences of log p_t(x) under the grid model.
    n_edges   (F,)      weighted number of edges, sum_b m[f, b] * (L - 1).
    means     (F, B, L) posterior means, when asked for.
    per_seq   (F, B)    log p_t(x) of every sequence (unweighted).
    With `stats=False` xi and site1 are None: scoring needs only means and evidences, a third less work.
    """

    xi: torch.Tensor
    site1: torch.Tensor
    log_ev: torch.Tensor
    n_edges: torch.Tensor
    means: torch.Tensor | None = None
    per_seq: torch.Tensor | None = None
    safe: bool = False                     # whether the messages had to be rescaled before every product


def _as_fit_tensor(v, F: int, B: int, like: torch.Tensor) -> torch.Tensor:
    t = torch.as_tensor(v, dtype=like.dtype, device=like.device)
    if t.dim() == 0:
        t = t.expand(F, B)
    elif t.dim() == 1:                     # one value per fit
        t = t[:, None].expand(F, B)
    return t


def _per_fit(v, F: int, N: int, like: torch.Tensor) -> torch.Tensor:
    t = torch.as_tensor(v, dtype=like.dtype, device=like.device)
    return t[None, :].expand(F, N) if t.dim() == 1 else t


def _guard(v: torch.Tensor, what: str, check: bool) -> None:
    if check and (not bool(torch.isfinite(v).all()) or bool((v <= 0).any())):
        raise FloatingPointError(f"{what} lost all mass (or went non-finite).")


def split_rows(log_K: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(kernel with the largest entry of every row k set to 1, the logs taken out). The log r(k) of the best way into point k joins the
    log-likelihood of that site, so what a spike costs (hundreds of nats a site) is never exponentiated. Exact: K(k, j) = e^r(k) K'(k, j)."""
    r = log_K.amax(-1).clamp_min(-1e6)
    return (log_K - r[..., None]).clamp_min_(LOG_FLOOR).exp_(), r


def _unit(v: torch.Tensor, dim=-1) -> tuple[torch.Tensor, torch.Tensor]:
    """(v rescaled to a largest value of 1, the scale), so that two small factors never multiply."""
    c = v.amax(dim, keepdim=True)
    return v / c, c


def estep(log_K: torch.Tensor, grid, weights, X: torch.Tensor, alpha, delta, mask=None, log_mu=None,
          *, return_means: bool = False, check: bool = True, stats: bool = True, safe: bool = False) -> EStepResult:
    """Exact grid-BP E-step for F fits at once. See the module docstring for shapes. A plain sweep first; if any of its sums came near the
    smallest double (a long spike under a narrow kernel), a second one that rescales the messages before every product. `safe=True` goes
    straight to the second: worth it when the last call on the same data needed it (`EStepResult.safe`)."""
    args = (log_K, grid, weights, X, alpha, delta, mask, log_mu, return_means, stats)
    if not safe:
        r, sums = _sweep(*args, safe=False, check=False)
        if bool(torch.stack([s.amin() for s in sums]).amin() > TINY):              # the only synchronisation with the device; nan fails it
            return r
        del r, sums
    return _sweep(*args, safe=True, check=check)[0]


def _sweep(log_K, grid, weights, X, alpha, delta, mask, log_mu, return_means, stats, *, safe, check) -> tuple[EStepResult, list]:
    """One forward-backward sweep, and every sum it divided by."""
    unit = _unit if safe else (lambda v: (v, None))
    sums = []
    F, N, _ = log_K.shape
    _, B, L = X.shape
    if L < 2:
        raise ValueError("a chain needs at least two sites")
    like = log_K
    g = _per_fit(grid, F, N, like)
    w = _per_fit(weights, F, N, like)
    X = X.to(like.dtype)
    a = _as_fit_tensor(alpha, F, B, like)
    d = _as_fit_tensor(delta, F, B, like)
    m = torch.ones(F, B, dtype=like.dtype, device=like.device) if mask is None else \
        torch.as_tensor(mask, dtype=like.dtype, device=like.device)
    lmu = (-0.5 * g ** 2 - 0.5 * LOG_2PI) if log_mu is None else _per_fit(log_mu, F, N, like)

    K, into = split_rows(log_K)
    KT = K.transpose(1, 2)
    # likelihood tables, row-shifted per (fit, sequence, site); shifts return in the evidence
    # built in place: this is the largest array of the call, and temporaries of its size would double the peak memory
    ell = X[:, :, :, None] - a[:, :, None, None] * g[:, None, None, :]         # (F, B, L, N)
    ell.square_().mul_(-0.5).div_(d[:, :, None, None])
    ell[:, :, 0] += lmu[:, None]
    ell[:, :, 1:] += into[:, None, None]
    shift = ell.amax(dim=3)                                                      # (F, B, L)
    ell.sub_(shift[..., None]).exp_()
    wb = w[:, None, :]                                                           # (F, 1, N)

    fwd = torch.empty(L, F, B, N, dtype=like.dtype, device=like.device)
    fmass = torch.empty(L - 1, F, B, dtype=like.dtype, device=like.device)
    fwd[0] = 1.0                                                                 # the first site's law sits in ell, like every row's scale
    scale = 0.0
    for i in range(L - 1):
        seen, c = unit(fwd[i] * ell[:, :, i, :])
        out = torch.bmm(seen * wb, KT)                                          # (F, B, N)
        mass = (out * wb).sum(-1)
        _guard(mass, f"forward message {i + 1}", check)
        sums.append(mass)
        fmass[i] = mass
        if safe:
            scale = scale + torch.log(c[..., 0])
        fwd[i + 1] = out / mass[..., None]

    C = torch.zeros(F, N, N, dtype=like.dtype, device=like.device) if stats else None
    means = torch.empty(F, B, L, dtype=like.dtype, device=like.device) if return_means else None
    bwd = torch.ones(F, B, N, dtype=like.dtype, device=like.device)
    gw = g * w
    for i in range(L - 1, 0, -1):
        if return_means:
            raw = unit(fwd[i] * ell[:, :, i, :])[0] * bwd
            sums.append((raw * wb).sum(-1))
            means[:, :, i] = (raw * gw[:, None, :]).sum(-1) / sums[-1]
        G = unit(bwd * ell[:, :, i, :])[0] * wb                                  # (F, B, N)
        # edge (i-1, i): unnormalised pairwise belief F_{i-1}(j) K(k, j) G_i(k); its partition is
        # sum_k G_i(k) (F_{i-1} K^T)(k) = fmass[i-1] * sum_k G_i(k) fwd_i(k); each factor divides the array it belongs to
        if stats:
            part = (G * fwd[i]).sum(-1)                                          # (F, B)
            _guard(part, f"pairwise belief {i}", check)
            sums.append(part)
            Fprev = unit(fwd[i - 1] * ell[:, :, i - 1, :])[0] * wb / fmass[i - 1][..., None]
            C += torch.bmm((G * (m / part)[..., None]).transpose(1, 2), Fprev)   # (F, N, N)
        out = torch.bmm(G, K)
        mass = (out * wb).sum(-1)
        _guard(mass, f"backward message {i - 1}", check)
        sums.append(mass)
        bwd = out / mass[..., None]
    raw1 = unit(fwd[0] * ell[:, :, 0, :])[0] * bwd
    mass1 = (raw1 * wb).sum(-1)
    if return_means:
        means[:, :, 0] = (raw1 * gw[:, None, :]).sum(-1) / mass1
    site1 = ((raw1 / mass1[..., None]) * wb * m[..., None]).sum(1) if stats else None   # (F, N)

    tail = (fwd[L - 1] * ell[:, :, L - 1, :] * wb).sum(-1)                       # (F, B)
    sums += [mass1, tail]
    log_const = shift.sum(-1) + L * (-0.5 * torch.log(2.0 * math.pi * d))
    per_seq = torch.log(fmass).sum(0) + scale + torch.log(tail) + log_const              # (F, B)
    log_ev = (m * per_seq).sum(-1)
    xi = C * K if stats else None
    n_edges = m.sum(-1) * (L - 1)
    return EStepResult(xi=xi, site1=site1, log_ev=log_ev, n_edges=n_edges, means=means, per_seq=per_seq, safe=safe), sums


def estep_chunked(log_K, grid, weights, X, alpha, delta, mask=None, log_mu=None, *, seq_chunk: int | None = None,
                  return_means: bool = False, check: bool = True, stats: bool = True, safe: bool = False) -> EStepResult:
    """`estep` over blocks of sequences, summed. The statistics are additive over sequences, so the
    result equals the unchunked one to round-off; `seq_chunk` is purely a memory knob."""
    F, B, L = X.shape
    if seq_chunk is None or seq_chunk >= B:
        return estep(log_K, grid, weights, X, alpha, delta, mask, log_mu, return_means=return_means, check=check,
                     stats=stats, safe=safe)
    like = log_K
    a = _as_fit_tensor(alpha, F, B, like)
    d = _as_fit_tensor(delta, F, B, like)
    m = torch.ones(F, B, dtype=like.dtype, device=like.device) if mask is None else \
        torch.as_tensor(mask, dtype=like.dtype, device=like.device)
    total = None
    means, per = [], []
    for s in range(0, B, seq_chunk):
        sl = slice(s, s + seq_chunk)
        r = estep(log_K, grid, weights, X[:, sl], a[:, sl], d[:, sl], m[:, sl], log_mu,
                  return_means=return_means, check=check, stats=stats, safe=safe)
        safe = r.safe                                      # one spike is a sign of others
        means.append(r.means)
        per.append(r.per_seq)
        if total is None:
            total = r
        else:
            total = EStepResult(xi=total.xi + r.xi if stats else None, site1=total.site1 + r.site1 if stats else None,
                                log_ev=total.log_ev + r.log_ev, n_edges=total.n_edges + r.n_edges)
        total.safe = safe
    total.per_seq = torch.cat(per, dim=1)
    total.means = torch.cat(means, dim=1) if return_means else None
    return total


def posterior_mean(log_K, grid, weights, X, alpha, delta, log_mu=None, *, seq_chunk: int | None = None):
    """(F, B, L) posterior means E[a | x] (the denoiser; the score follows by Tweedie)."""
    return estep_chunked(log_K, grid, weights, X, alpha, delta, None, log_mu, seq_chunk=seq_chunk,
                         return_means=True, stats=False).means


def memory_bytes(F: int, B: int, L: int, N: int, itemsize: int = 8) -> int:
    """Peak working set of one `estep` call, roughly: ell + fwd (L F B N each) plus a few (F, B, N)
    and (F, N, N) temporaries. Used to choose `seq_chunk` for a device's memory."""
    return itemsize * (2 * L * F * B * N + 8 * F * B * N + 4 * F * N * N)


def choose_seq_chunk(F: int, B: int, L: int, N: int, budget_bytes: float, itemsize: int = 8) -> int:
    """The largest sequence block whose `estep` fits in `budget_bytes`."""
    per_seq = itemsize * (2 * L * F * N + 8 * F * N)
    fixed = itemsize * 4 * F * N * N
    room = max(budget_bytes - fixed, per_seq)
    return int(max(1, min(B, room // per_seq)))
