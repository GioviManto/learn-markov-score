"""Choosing among fitted kernels, or combining them, from held-out noisy sequences only.

Pick one: the candidate with the lowest validation DSM or the highest held-out evidence.

Combine: BP gives every kernel m the density p_m(y) of a whole noisy sequence. If a sequence is drawn from kernel m with
probability w_m, the exact denoiser of that mixture is

    E[eps | y] = sum_m p(m | y) E_m[eps | y],     p(m | y) proportional to w_m p_m(y),

each kernel's own denoiser weighted by how well that kernel explains the sequence at hand. The weights w maximise the held-out
evidence sum_s log sum_m w_m p_m(y_s), a concave problem that EM solves (stacking of predictive densities)."""
from __future__ import annotations

import numpy as np


def pick(val_dsm=None, val_ev=None) -> int:
    return int(np.nanargmin(val_dsm)) if val_dsm is not None else int(np.nanargmax(val_ev))


def _softmax(a, axis):
    a = a - a.max(axis, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis, keepdims=True)


def stacking_weights(per_seq, iters=2000, tol=1e-10):
    """per_seq (M, S) log p_m(y_s) -> weights (M,) on the simplex."""
    lp = np.asarray(per_seq, float)
    w, last = np.full(len(lp), 1.0 / len(lp)), -np.inf
    for _ in range(iters):
        with np.errstate(divide="ignore"):
            a = np.log(w)[:, None] + lp
        top = a.max(0)
        ll = float(np.mean(top + np.log(np.exp(a - top).sum(0))))
        w = _softmax(a, 0).mean(1)
        if ll - last < tol:
            break
        last = ll
    return w


def combine(per_seq, pred, weights):
    """The mixture's denoiser: pred (M, S, L), per_seq (M, S), weights (M,) -> (S, L)."""
    with np.errstate(divide="ignore"):
        r = _softmax(np.log(np.asarray(weights, float))[:, None] + np.asarray(per_seq, float), 0)
    return np.einsum("ms,msl->sl", r, pred)
