"""Fixed-size denoisers on longer sequences (E119, E118), and two diagnostics of the transformer's position bias.

A network trained on windows of d sites is run on a sequence of L >= d sites window by window, the standard inference
for a fixed-size model on a larger input (fully convolutional networks, Long et al. 2015; MultiDiffusion, Bar-Tal et
al. 2023, for diffusion models):

    centre    windows every d/2 sites; each site takes its value from the window whose centre is nearest (the middle half
              of every window; the sequence's first and last d/4 sites come from the first and last window)
    average   windows every `stride` sites (default d/4); each site averages every window that contains it
              (MultiDiffusion's fusion with uniform weights)

At L = d both are the network itself. A posterior-mean function pm(X, t) on (B, d[, ch]) arrays becomes one on
(B, L[, ch]) arrays.

The transformer's relative-position bias (nn_torch.RelPosAttention) has one entry per distance up to max_dist and one
shared entry for every distance at or beyond it. Trained on windows of d <= max_dist sites, the entries at distances
d .. max_dist are never used, get no gradient and keep their initial value 0. Two copies of a trained transformer
separate the two reasons it degrades beyond its training length (LM-Infinite, Han et al. 2024: unseen distances and
too many attended sites):

    with_far_bias_fixed    the untrained entries set to the learned entry at distance d - 1 (same sign of distance)
    with_local_attention   attention masked beyond a radius (d - 1: every attention row sees only trained distances)
"""
from __future__ import annotations

import copy

import numpy as np


def window_starts(L: int, d: int, stride: int) -> np.ndarray:
    """Starts 0, stride, 2 stride, ... and L - d (so the last window ends at the last site)."""
    if L < d:
        raise ValueError(f"sequence of {L} sites is shorter than the window ({d})")
    if stride < 1:
        raise ValueError(f"stride {stride}")
    s = list(range(0, L - d + 1, int(stride)))
    if s[-1] != L - d:
        s.append(L - d)
    return np.asarray(s, dtype=np.int64)


def slide_pm(pm, d: int = 32, mode: str = "centre", stride: int | None = None):
    """pm on windows of d sites -> pm on any L >= d (see the module docstring for the two modes)."""
    if mode not in ("centre", "average"):
        raise ValueError(mode)
    step = int(stride) if stride is not None else (d // 2 if mode == "centre" else d // 4)

    def f(X, t):
        X = np.asarray(X)
        L = X.shape[1]
        if L == d:
            return pm(X, t)
        st = window_starts(L, d, step)
        idx = st[:, None] + np.arange(d)[None, :]                       # (W, d)
        B, W, tail = X.shape[0], len(st), X.shape[2:]
        out = np.asarray(pm(X[:, idx].reshape(B * W, d, *tail), t)).reshape(B, W, d, *tail)
        if mode == "centre":
            site = np.arange(L)
            j = np.argmin(np.abs(site[:, None] - (st + (d - 1) / 2.0)[None, :]), axis=1)   # ties: the earlier window
            return out[:, j, site - st[j]]
        acc = np.zeros(X.shape, dtype=np.float64)
        cnt = np.zeros(L)
        for w, s in enumerate(st):
            acc[:, s:s + d] += out[:, w]
            cnt[s:s + d] += 1.0
        return acc / cnt.reshape((1, L) + (1,) * len(tail))
    return f


def _attention_layers(model):
    from markov_score.nn_torch import RelPosAttention
    return [m for m in model.modules() if isinstance(m, RelPosAttention)]


def far_bias_report(model, d_train: int = 32) -> dict:
    """Largest |entry| at distances >= d_train and the mean entry at distance d_train - 1, over heads and layers."""
    far, near = [], []
    for a in _attention_layers(model):
        md = int(a.max_dist)
        if md < d_train:
            continue
        b = a.bias.detach().cpu().numpy()                                  # (heads, 2 md + 1), index = distance + md
        far.append(np.abs(np.concatenate([b[:, : md - d_train + 1], b[:, md + d_train:]], axis=1)).max())
        near.append(np.concatenate([b[:, md - d_train + 1], b[:, md + d_train - 1]]).mean())
    return dict(far_bias_absmax=float(max(far)) if far else np.nan, bias_d31_mean=float(np.mean(near)) if near else np.nan)


def with_far_bias_fixed(model, d_train: int = 32):
    """A copy whose bias entries at distances >= d_train equal its entry at distance d_train - 1 (same sign)."""
    import torch
    m = copy.deepcopy(model)
    with torch.no_grad():
        for a in _attention_layers(m):
            md = int(a.max_dist)
            if md < d_train:
                continue
            b = a.bias
            b[:, : md - d_train + 1] = b[:, md - d_train + 1: md - d_train + 2]          # distances <= -d_train
            b[:, md + d_train:] = b[:, md + d_train - 1: md + d_train]                  # distances >= +d_train
    m.eval()
    return m


def with_local_attention(model, radius: int = 31):
    """A copy whose attention rows see only sites within `radius` of the query."""
    m = copy.deepcopy(model)
    for a in _attention_layers(m):
        a.mask_radius = int(radius)
    m.eval()
    return m
