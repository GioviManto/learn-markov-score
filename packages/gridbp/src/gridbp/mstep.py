"""The generalised M-step for families without a closed form: Adam on Q with a per-fit line search.

`markov_score.energy_kernel.NeuralEnergyKernel.m_step` (with `fresh_on_reject`), batched. Each fit has its own Adam
moments, step count and learning rate. `n_inner` Adam steps are taken; a fit whose Q did not rise is redone from its own
start at half the rate with fresh moments, up to `max_halvings` times, while the accepted fits wait. So Q never falls
in any fit, and one difficult fit cannot disturb its neighbours in the stack.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

B1, B2, EPS = 0.9, 0.999, 1e-8


@dataclass
class GEMState:
    m: dict
    v: dict
    step: torch.Tensor          # (F,) Adam steps taken
    lr: torch.Tensor            # (F,)

    @classmethod
    def fresh(cls, params, lr: float):
        any_p = next(iter(params.values()))
        F = any_p.shape[0]
        return cls({k: torch.zeros_like(p) for k, p in params.items()}, {k: torch.zeros_like(p) for k, p in params.items()},
                   torch.zeros(F, dtype=any_p.dtype, device=any_p.device),
                   torch.full((F,), lr, dtype=any_p.dtype, device=any_p.device))


def _v(t, like):
    return t.view(-1, *[1] * (like.dim() - 1))


def active_columns(xi: torch.Tensor, tol: float = 1e-15) -> slice:
    """The contiguous range of origins j that carry any transition mass in any fit of the stack. The columns outside
    contribute nothing to Q or its gradient, and on a wide grid they are most of the work."""
    col = torch.nan_to_num(xi.sum(1) / xi.sum((1, 2))[:, None], nan=0.0).amax(0) > tol
    ix = torch.nonzero(col).flatten()
    if len(ix) == 0:                                  # every fit is broken
        return slice(0, 1)
    return slice(int(ix[0]), int(ix[-1]) + 1)


def gem_step(family, params, st: GEMState, xi, n_edges, g, w, *, n_inner=10, max_halvings=6, lr_max=1e-2, log_k0=None, g_in=None, block=None):
    """One generalised M-step for every fit. Returns (params, state). `log_k0`: the kernel matrices at `params`, if the
    E-step already has them, which saves one evaluation. `g_in`: the inputs, one per column of xi, if they are not the grid.
    `block`: columns per pass; Q is a sum over columns, so this only bounds the memory."""
    js = active_columns(xi)
    xj, gj = xi[:, :, js] / n_edges[:, None, None], (g if g_in is None else g_in)[:, js]

    cuts = [slice(None)] if block is None or block >= gj.shape[1] else [slice(s, s + block) for s in range(0, gj.shape[1], block)]

    def q(p, ix, c):
        return (xj[ix][:, :, c] * family.log_k(p, g[ix], gj[ix][:, c], w[ix])).sum((1, 2))

    def grad(p, ix):                                  # None: a frozen parameter
        total = None
        for c in cuts:
            part = torch.autograd.grad(-q(p, ix, c).sum(), list(p.values()), allow_unused=True)
            total = part if total is None else [None if a is None else a + b for a, b in zip(total, part)]
        return total

    F = xi.shape[0]
    todo = torch.arange(F, device=xi.device)
    with torch.no_grad():
        q0 = sum(q(params, todo, c) for c in cuts) if log_k0 is None else (xj * log_k0[:, :, js]).sum((1, 2))
    out = {k: p.clone() for k, p in params.items()}
    m_out, v_out = {k: p.clone() for k, p in st.m.items()}, {k: p.clone() for k, p in st.v.items()}
    step_out, lr_out, lr = st.step.clone(), st.lr.clone(), st.lr.clone()
    for attempt in range(max_halvings + 1):
        p = {k: x[todo].clone().requires_grad_(True) for k, x in params.items()}
        if attempt == 0:
            m, v, step = {k: x[todo].clone() for k, x in st.m.items()}, {k: x[todo].clone() for k, x in st.v.items()}, st.step[todo].clone()
        else:
            m, v, step = {k: torch.zeros_like(x) for k, x in p.items()}, {k: torch.zeros_like(x) for k, x in p.items()}, torch.zeros_like(st.step[todo])
        for _ in range(n_inner):
            grads = grad(p, todo)
            step = step + 1
            c1, c2 = 1 - B1 ** step, torch.sqrt(1 - B2 ** step)
            with torch.no_grad():
                for (k, x), gr in zip(p.items(), grads):
                    if gr is None:
                        continue
                    m[k].mul_(B1).add_(gr, alpha=1 - B1)
                    v[k].mul_(B2).addcmul_(gr, gr, value=1 - B2)
                    x.sub_(_v(lr[todo] / c1, x) * m[k] / (v[k].sqrt() / _v(c2, x) + EPS))
        with torch.no_grad():
            q1 = sum(q(p, todo, c) for c in cuts)
            ok = torch.isfinite(q1) & (q1 >= q0[todo])
            done = todo[ok]
            for k in p:
                out[k][done], m_out[k][done], v_out[k][done] = p[k].detach()[ok], m[k][ok], v[k][ok]
            step_out[done] = step[ok]
            lr_out[done] = (lr[done] * 1.25).clamp_max(lr_max) if attempt == 0 else lr[done]
            todo = todo[~ok]
            if len(todo) == 0:
                break
            lr[todo] *= 0.5
    if len(todo):                                     # every attempt rejected: keep the parameters, drop the moments
        lr_out[todo] = lr[todo]
        step_out[todo] = 0
        for k in m_out:
            m_out[k][todo], v_out[k][todo] = 0, 0
    return out, GEMState(m_out, v_out, step_out, lr_out)
