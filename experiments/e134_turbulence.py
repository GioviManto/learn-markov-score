#!/usr/bin/env python
"""E134 — Lagrangian turbulence (Marc's request I): our kernels against the best chain of each order on TURB-Lagr.

Data: 20480 particles of TURB-Lagr's Lagr_u3c_diffusion.h5 (Li, Biferale et al., Nat. Mach. Intell. 2024), velocities
(P, 2000, 3) float32 at dt_s = 0.107 tau_eta, in one .npy (memory-mapped). Components pooled as one-component series.
A fixed 4096-particle test set; seed k trains on 1536 particles and validates on 256 of its own disjoint block.

Per (step s, seed): a data row (the test series at step s); nk1 = neural first-order energy kernel (clean ML on 401
points, chain + BP diffusion samples); nk2 = neural pair energy kernel (clean ML on triples, chain + pair-BP diffusion
samples); boot1-3 = grid-free local bootstrap of order 1-3 (the best chain of each order); ar1, ar2 = Gaussian floors.
nk1em = the neural first-order kernel fitted by EM through diffusion (the paper's protocol: 4096 windows of 32 sites,
each noised once at one of the 12 levels of the frozen schedule); nk1w = clean ML on the same windows from the same
initial kernel (amendment of 21 Dec 2026). Both sampled by chain and by BP diffusion. nk2em / nk2w = the same pair for
the neural pair kernel (pair-BP E-step, ar2_kernel.fit_pair_em), at the coarse steps (second amendment, 21 Dec) and
at s = 10 on a shorter ladder (third amendment, 21 Dec).
Every sample set is summarised by S2, F4, F6, zeta(4, tau), the |increment| correlation, the velocity autocorrelation
and the one-step tail mass at lags tau = m s.

PREDECLARED in experiments/registry/E134.json (G1-G4, P1-P8) before this file was written; nk1em/nk1w and P9-P11
registered as an amendment on 21 Dec 2026, nk2em/nk2w and P13-P15 as a second one and their s = 10 cells and P16-P18
as a third one the same day, all before any output.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e56_kernel_families as e56  # noqa: E402
import e58_clean_kernel as e58  # noqa: E402
import e109_generation_paper as e109  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from frozen_config import FROZEN  # noqa: E402
from markov_score import ancestral as an  # noqa: E402
from markov_score import pair_bp  # noqa: E402
from markov_score.ar2_kernel import clean_triples, fit_pair_em  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402
from markov_score.em import clean_statistics, fit_em  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

DT_OVER_TAU = 2.25e-3 / 0.021          # sampling step / tau_eta (Li et al., Table I)
GROUPS = ("nk2em", "nk2", "nk1em", "nk1", "nk1w", "nk2w", "boot", "floor", "data")    # longest cells first
PAIR_WINDOW_GROUPS = ("nk2em", "nk2w")      # run only at cfg["pair_em_steps"]
T_SCHEDULE = tuple(FROZEN.t_grid)      # the paper's 12 diffusion levels, 0.05 to 3
# Pair-window fits (nk2em, nk2w) per step, third amendment (22 Dec 2026): at s = 10 the pair-BP E-step at G = 201 costs
# about 135 s on 1024 windows with 24 single-threaded processes on one node (job 847872), so s = 10 uses the first 1024
# EM windows and stops at 320 iterations; s = 20 and 50 keep the second amendment's 4096 windows and 640 iterations.
PAIR_EM_WINDOWS = {10: 1024, 20: 4096, 50: 4096}
LADDER2_EM = {10: (5, 10, 20, 40, 80, 160, 320), 20: (5, 10, 20, 40, 80, 160, 320, 640),
              50: (5, 10, 20, 40, 80, 160, 320, 640)}

SETTINGS = dict(
    data_path=os.environ.get("MSD_TURB_LAGR", str(Path.home() / "msd-icml" / "data" / "turb_lagr" / "turb_lagr_e134.npy")),
    steps=(10, 20, 50), seeds=tuple(range(8)), n_test=4096, n_train=1536, n_val=256, half_width=6.0, grid1=401,
    grid2={10: 201, 20: 121, 50: 81}, hidden=16, lr=1e-2, inner=10, ladder1=e56.LADDER, ladder2=(5, 10, 20, 40, 80, 160),
    n_keep=1024, n_diff1=256, n_diff2=32, gen_steps=400, t_min=0.005, t_max=3.0, knn=64, max_train=6_000_000,
    lag_samples=(10, 20, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000), pair_mem=1e9,
    n_em=4096, em_sites=int(FROZEN.n_sites), em_tol=1e-12, torch_threads=1,
    pair_em_steps=(10, 20, 50), pair_em_windows=PAIR_EM_WINDOWS, ladder2_em=LADDER2_EM)
QUICK = dict(steps=(10, 50), seeds=(0,), n_test=64, n_train=48, n_val=16, grid1=101, grid2={10: 31, 20: 31, 50: 31},
             hidden=8, ladder1=(2, 4), ladder2=(2, 4), n_keep=16, n_diff1=8, n_diff2=4, gen_steps=10, max_train=200_000,
             n_em=48, em_sites=8, pair_em_steps=(50,), pair_em_windows={10: 24, 20: 48, 50: 48},
             ladder2_em={10: (2, 4), 20: (2, 4), 50: (2, 4)})


# ============================================================================================ data

def load_split(cfg, seed):
    """Series (rows = particle x component, 2000 samples) of the test, train and val particles, in training-sd units."""
    V = np.load(cfg["data_path"], mmap_mode="r")
    perm = rng_for("e134-split").permutation(len(V))
    nt, ntr, nv = int(cfg["n_test"]), int(cfg["n_train"]), int(cfg["n_val"])
    a = nt + int(seed) * (ntr + nv)
    if a + ntr + nv > len(V):
        raise ValueError(f"seed {seed} needs particles up to {a + ntr + nv}, the file has {len(V)}")
    idx = {"test": perm[:nt], "train": perm[a:a + ntr], "val": perm[a + ntr:a + ntr + nv]}
    ser = {}
    for k, ix in idx.items():
        x = np.asarray(V[np.sort(ix)], dtype=np.float64)
        ser[k] = np.transpose(x, (0, 2, 1)).reshape(-1, x.shape[1])
    sd = float(ser["train"].std())
    return {k: v / sd for k, v in ser.items()}, sd


def views(X, s, all_offsets):
    """Rows of the series at step s: from every offset (training) or from offset 0 (test)."""
    Ls = X.shape[1] // s
    return np.concatenate([X[:, o:o + Ls * s:s] for o in (range(s) if all_offsets else (0,))])


def ladder(cfg):
    return np.geomspace(cfg["t_max"], cfg["t_min"], int(cfg["gen_steps"]) + 1)


def em_windows(cfg, s, seed, A):
    """n_em windows of em_sites consecutive sites, each from a random training row at step s and a random start."""
    r, d, n = rng_for("e134-em-windows", s, seed), int(cfg["em_sites"]), int(cfg["n_em"])
    if A.shape[1] < d:
        raise ValueError(f"step {s}: rows of {A.shape[1]} sites, windows need {d}")
    rows, starts = r.integers(0, len(A), n), r.integers(0, A.shape[1] - d + 1, n)
    return A[rows[:, None], starts[:, None] + np.arange(d)[None, :]]


def em_groups(Wn, s, seed):
    """The paper's diffusion data: the windows split over the 12 levels, each window noised once at its level."""
    idx = np.array_split(rng_for("e134-em-split", s, seed).permutation(len(Wn)), len(T_SCHEDULE))
    noise = rng_for("e134-em-noise", s, seed)
    out = []
    for t, ix in zip(T_SCHEDULE, idx):
        al, de = alpha_delta(t)
        out.append((al * Wn[ix] + np.sqrt(de) * noise.standard_normal(Wn[ix].shape), al, de))
    return out


# ============================================================================================ statistics

def lags(cfg, s, Ls):
    return [m for m in sorted({max(1, round(l / s)) for l in cfg["lag_samples"]}) if m < Ls - 1]


def stats(cfg, Y, s) -> dict:
    Y = np.asarray(Y, dtype=np.float64)
    ms = lags(cfg, s, Y.shape[1])
    S = {p: np.array([np.mean((Y[:, m:] - Y[:, :-m]) ** p) for m in ms]) for p in (2, 4, 6)}
    F4b = np.array([[np.mean((Y[b, m:] - Y[b, :-m]) ** 4) / np.mean((Y[b, m:] - Y[b, :-m]) ** 2) ** 2 for m in ms]
                    for b in np.array_split(np.arange(len(Y)), 4)])
    a = np.abs(Y[:, 1:] - Y[:, :-1])
    a = a - a.mean()
    yv = Y - Y.mean()
    d1 = (Y[:, 1:] - Y[:, :-1]).ravel()
    d1 = np.abs(d1) / d1.std()
    j = lambda v: ";".join(f"{float(x):.6g}" for x in v)
    return dict(n_seq=len(Y), seq_len=Y.shape[1], m=j(ms), tau=j(np.array(ms) * s * DT_OVER_TAU), S2=j(S[2]),
                F4=j(S[4] / S[2] ** 2), F6=j(S[6] / S[2] ** 3), F4_lo=j(F4b.min(0)), F4_hi=j(F4b.max(0)),
                zeta4=j(np.diff(np.log(S[4])) / np.diff(np.log(S[2]))),
                acf_abs=j([np.mean(a[:, m:] * a[:, :-m]) / np.mean(a * a) for m in ms]),
                acf_v=j([np.mean(yv[:, m:] * yv[:, :-m]) / np.mean(yv * yv) for m in ms]),
                tail5=float(np.mean(d1 > 5)), tail10=float(np.mean(d1 > 10)), var=float(Y.var()))


# ============================================================================================ samplers

def sample_pair_chain(lk2, mu2, grid, w, n, L, rng):
    """Ancestral samples of the pair chain: lk2[k, j, i] = log K2(u_k | u_j, u_i) (densities under w over k), first
    pair from mu2[j, i] = p(a_2 = u_j, a_1 = u_i) (under w x w). Values on the grid."""
    G = len(grid)
    P = np.exp(lk2 - lk2.max(axis=0, keepdims=True)) * w[:, None, None]
    C = np.cumsum(P / P.sum(axis=0, keepdims=True), axis=0)
    p0 = (mu2 * w[:, None] * w[None, :]).ravel()
    f = np.searchsorted(np.cumsum(p0 / p0.sum()), rng.random(n), side="right").clip(0, G * G - 1)
    idx = np.empty((n, L), dtype=np.int64)
    idx[:, 1], idx[:, 0] = f // G, f % G
    for t in range(2, L):
        idx[:, t] = (C[:, idx[:, t - 1], idx[:, t - 2]] < rng.random(n)[None, :]).sum(axis=0).clip(0, G - 1)
    return grid[idx]


def gen_boot(cfg, A, start, Ls, p, rng):
    """Order-p local bootstrap: next increment copied from one of the K nearest training states."""
    sd = float((A[:, 1:] - A[:, :-1]).std())
    L = A.shape[1]
    cols = [A[:, p - 1:L - 1]] + [(A[:, p - j:L - j] - A[:, p - j - 1:L - j - 1]) / sd for j in range(1, p)]
    F = np.stack([c.ravel() for c in cols], axis=1)
    nxt = (A[:, p:] - A[:, p - 1:L - 1]).ravel()
    if len(F) > cfg["max_train"]:
        keep = rng.choice(len(F), int(cfg["max_train"]), replace=False)
        F, nxt = F[keep], nxt[keep]
    tree = cKDTree(F, balanced_tree=False, compact_nodes=False)
    K = min(int(cfg["knn"]), len(F))
    out = np.empty((len(start), Ls))
    out[:, :p] = start[:, :p]
    for k in range(p - 1, Ls - 1):
        q = [out[:, k]] + [(out[:, k - j + 1] - out[:, k - j]) / sd for j in range(1, p)]
        _, ix = tree.query(np.stack(q, axis=1), k=K, workers=1)
        ix = ix.reshape(len(start), -1)
        out[:, k + 1] = out[:, k] + nxt[ix[np.arange(len(ix)), rng.integers(0, ix.shape[1], len(ix))]]
    return out


def gen_ar(A, start, Ls, p, rng):
    y = A[:, p:].ravel()
    X = np.stack([A[:, p - j:A.shape[1] - j].ravel() for j in range(1, p + 1)], axis=1)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    sd = float(np.std(y - X @ coef))
    out = np.empty((len(start), Ls))
    out[:, :p] = start[:, :p]
    for k in range(p - 1, Ls - 1):
        out[:, k + 1] = sum(coef[j] * out[:, k - j] for j in range(p)) + sd * rng.standard_normal(len(start))
    return out


# ============================================================================================ pair kernel, occupied columns

def occupied_pair_kernel():
    """NeuralPairEnergyKernel whose M-step evaluates the energy only on the (a_{t-1}, a_{t-2}) columns that carry
    triple counts. A column with no counts contributes exactly zero to Q = sum xi3 log K2 / sum xi3 and to its
    gradient, so the objective, the Adam steps and the accept/reject rule are those of the base class; only the cost
    falls, from G^3 to G x (occupied columns). Defined in a function so torch is imported only by the nk2 cells."""
    import copy
    from dataclasses import dataclass, replace

    import torch

    from markov_score.energy_kernel import _cpu
    from markov_score.neural_pair_kernel import NeuralPairEnergyKernel

    @dataclass(frozen=True)
    class OccupiedPairKernel(NeuralPairEnergyKernel):
        def _cols_log_k2(self, net, grid, weights, cj, ci):
            u = torch.as_tensor(grid, dtype=torch.float64) * (2.0 / self.half_width)
            n, m = len(grid), len(cj)
            k_ = u[:, None].expand(n, m)
            j_ = u[cj][None, :].expand(n, m)
            i_ = u[ci][None, :].expand(n, m)
            logits = -net(torch.stack([i_, j_, k_], dim=-1).reshape(-1, 3)).reshape(n, m)
            log_w = torch.log(torch.as_tensor(weights, dtype=torch.float64))
            return logits - torch.logsumexp(logits + log_w[:, None], dim=0, keepdim=True)

        def m_step(self, xi3, grid, weights):
            cj, ci = np.nonzero(np.asarray(xi3).sum(axis=0) > 0)
            xi = torch.as_tensor(np.asarray(xi3)[:, cj, ci], dtype=torch.float64)
            cj_t, ci_t = torch.as_tensor(cj), torch.as_tensor(ci)
            scale = 1.0 / max(float(xi.sum()), 1e-300)
            net = self._net()

            def q():
                return (xi * self._cols_log_k2(net, grid, weights, cj_t, ci_t)).sum() * scale

            with torch.no_grad():
                q0 = float(q())
            lr = self.lr
            for attempt in range(self.max_halvings + 1):
                net.load_state_dict(self.state)
                opt = torch.optim.Adam(net.parameters(), lr=lr)
                if self.opt_state is not None and attempt == 0:
                    opt.load_state_dict(copy.deepcopy(self.opt_state))
                    for g in opt.param_groups:
                        g["lr"] = lr
                for _ in range(self.n_inner):
                    opt.zero_grad(set_to_none=True)
                    (-q()).backward()
                    opt.step()
                with torch.no_grad():
                    q1 = float(q())
                if np.isfinite(q1) and q1 >= q0:
                    new_lr = min(lr * 1.25, self.lr_max) if attempt == 0 else lr
                    return replace(self, state={k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                                   lr=new_lr, opt_state=_cpu(opt.state_dict()), accepted=True)
                lr *= 0.5
            return replace(self, lr=lr, opt_state=None, accepted=False)

        def q(self, xi3, grid, weights) -> float:
            cj, ci = np.nonzero(np.asarray(xi3).sum(axis=0) > 0)
            with torch.no_grad():
                lk = self._cols_log_k2(self._net(), grid, weights, torch.as_tensor(cj), torch.as_tensor(ci)).numpy()
            x = np.asarray(xi3)[:, cj, ci]
            return float(np.sum(x * lk) / max(np.sum(x), 1e-300))

    return OccupiedPairKernel


# ============================================================================================ cells

def _select(saved, val):
    curve = {it: val(k) for it, k in sorted(saved.items())}
    finite = {it: v for it, v in curve.items() if np.isfinite(v)}
    if not finite:
        raise FloatingPointError("no finite validation NLL")
    best = min(finite, key=finite.get)
    return best, curve


def _fit_info(saved, best, curve, t0, kb):
    return dict(checkpoint=int(best), at_cap=int(best == max(saved)), val_nll=float(curve[best]),
                fit_wall=time.time() - t0, n_params=int(np.asarray(kb.theta).size),
                val_curve=";".join(f"{a}:{b:.6g}" for a, b in curve.items()))


def _k0(cfg, tag, s, seed):
    import torch
    from markov_score.energy_kernel import NeuralEnergyKernel
    torch.set_num_threads(int(cfg["torch_threads"]))
    return NeuralEnergyKernel.init(hidden=int(cfg["hidden"]), seed=int(rng_for(tag, s, seed).integers(2**31 - 1)),
                                   half_width=cfg["half_width"], lr=cfg["lr"], n_inner=int(cfg["inner"]), device="cpu",
                                   fresh_on_reject=True)


def _nk1_samplers(cfg, kb, grid, w, Ls):
    lk = kb.log_transition_matrix(grid)
    log_mu = e109.stationary_log_density(kb, grid, w)
    chain = lambda rng, n: an.sample_grid_chain(lk, log_mu, grid, w, n, Ls, rng)
    diff = lambda rng, n: e109.generate(e109.grid_pm(grid, w, lk, log_mu), (n, Ls), ladder(cfg), rng)
    return chain, diff, int(cfg["n_diff1"])


def _nk1(cfg, s, seed, ser, Ls, base):
    grid, w = make_grid(cfg["half_width"], int(cfg["grid1"]))
    A, Av = views(ser["train"], s, True), views(ser["val"], s, True)
    st, sv = clean_statistics(grid, A), clean_statistics(grid, Av)
    k0 = _k0(cfg, "e134-nk1-init", s, seed)
    t0 = time.time()
    saved, _ = e58.fit_clean_ladder(k0, grid, st, set(int(x) for x in cfg["ladder1"]))
    best, curve = _select(saved, lambda k: e58.clean_nll(k, grid, sv))
    kb = saved[best]
    return (_fit_info(saved, best, curve, t0, kb), *_nk1_samplers(cfg, kb, grid, w, Ls))


def _nk1_windows(cfg, s, seed, ser, Ls, base, em):
    """nk1w (clean ML) or nk1em (EM through diffusion) on the same windows, from the same initial kernel; checkpoint
    by the validation clean NLL, as nk1."""
    grid, w = make_grid(cfg["half_width"], int(cfg["grid1"]))
    Wn = em_windows(cfg, s, seed, views(ser["train"], s, True))
    sv = clean_statistics(grid, views(ser["val"], s, True))
    k0, ck = _k0(cfg, "e134-em-init", s, seed), set(int(x) for x in cfg["ladder1"])
    t0, extra = time.time(), {"n_windows": len(Wn), "window_sites": Wn.shape[1]}
    if em:
        _, tr, saved = fit_em(k0, grid, w, em_groups(Wn, s, seed), n_iters=max(ck), tol=float(cfg["em_tol"]),
                              checkpoints=ck)
        extra.update(em_iters=len(tr.log_evidence) - 1, em_stop=tr.stop_reason,
                     em_monotone_violation=float(tr.monotone_violation))
    else:
        saved, _ = e58.fit_clean_ladder(k0, grid, clean_statistics(grid, Wn), ck)
    best, curve = _select(saved, lambda k: e58.clean_nll(k, grid, sv))
    kb = saved[best]
    return ({**_fit_info(saved, best, curve, t0, kb), **extra}, *_nk1_samplers(cfg, kb, grid, w, Ls))


def _per_step(d, s):
    return d[s] if s in d else d[str(s)]


def _grid2(cfg, s):
    G = int(_per_step(cfg["grid2"], s))
    return (G, *make_grid(cfg["half_width"], G))


def _k2_0(cfg, tag, s, seed):
    import torch
    torch.set_num_threads(int(cfg["torch_threads"]))
    return occupied_pair_kernel().init(hidden=int(cfg["hidden"]), seed=int(rng_for(tag, s, seed).integers(2**31 - 1)),
                                       half_width=cfg["half_width"], lr=cfg["lr"], n_inner=int(cfg["inner"]))


def _clean_pair_ladder(k0, xi3, grid, w, ck):
    saved, cur, top = {}, k0, max(ck)
    for it in range(top + 1):
        if it in ck:
            saved[it] = cur
        if it < top:
            cur = cur.m_step(xi3, grid, w)
    return saved


def _nk2_samplers(cfg, kb, grid, w, Ls):
    lk2 = kb.log_k2(grid, w)
    mu2 = pair_bp.stationary_pair(lk2, w)
    lmu2 = np.log(np.maximum(mu2, 1e-300))
    pm = lambda X, t: pair_bp.pair_bp_batch(grid, w, lk2, X, *alpha_delta(t), lmu2)[0]
    chain = lambda rng, n: sample_pair_chain(lk2, mu2, grid, w, n, Ls, rng)
    diff = lambda rng, n: e109.generate(pm, (n, Ls), ladder(cfg), rng)
    return chain, diff, int(cfg["n_diff2"])


def _nk2(cfg, s, seed, ser, Ls, base):
    G, grid, w = _grid2(cfg, s)
    A, Av = views(ser["train"], s, True), views(ser["val"], s, True)
    xi3, xv = clean_triples(grid, A), clean_triples(grid, Av)
    k0 = _k2_0(cfg, "e134-nk2-init", s, seed)
    t0 = time.time()
    saved = _clean_pair_ladder(k0, xi3, grid, w, set(int(x) for x in cfg["ladder2"]))
    best, curve = _select(saved, lambda k: -k.q(xv, grid, w))
    kb = saved[best]
    info = {**_fit_info(saved, best, curve, t0, kb), "grid2": G, "final_lr": float(kb.lr)}
    pair_bp.MEMORY_BYTES = float(cfg["pair_mem"])
    return (info, *_nk2_samplers(cfg, kb, grid, w, Ls))


def _nk2_windows(cfg, s, seed, ser, Ls, base, em):
    """nk2w (clean ML on the triples of the windows) or nk2em (EM through pair-state BP on the noised windows), on the
    first pair_em_windows[s] EM windows of nk1em, from the same initial pair kernel, ladder2_em[s]; checkpoint by the
    validation NLL, as nk2."""
    G, grid, w = _grid2(cfg, s)
    Wn = em_windows(cfg, s, seed, views(ser["train"], s, True))[:int(_per_step(cfg["pair_em_windows"], s))]
    xv = clean_triples(grid, views(ser["val"], s, True))
    k0, ck = _k2_0(cfg, "e134-em2-init", s, seed), set(int(x) for x in _per_step(cfg["ladder2_em"], s))
    pair_bp.MEMORY_BYTES = float(cfg["pair_mem"])
    t0, extra = time.time(), {"n_windows": len(Wn), "window_sites": Wn.shape[1]}
    if em:
        saved, sec = fit_pair_em(k0, grid, w, em_groups(Wn, s, seed), ck)
        extra["em_iters"], extra["em_sec_per_iter"] = max(ck), float(sec)
    else:
        saved = _clean_pair_ladder(k0, clean_triples(grid, Wn), grid, w, ck)
    best, curve = _select(saved, lambda k: -k.q(xv, grid, w))
    kb = saved[best]
    info = {**_fit_info(saved, best, curve, t0, kb), "grid2": G, "final_lr": float(kb.lr), **extra}
    return (info, *_nk2_samplers(cfg, kb, grid, w, Ls))


def _cell(args):
    cfg, s, seed, group, out = args
    ser, sd = load_split(cfg, seed)
    D = views(ser["test"], s, False)
    Ls, n_chain = D.shape[1], len(D)
    base = dict(step=s, dt_tau=s * DT_OVER_TAU, seed=seed, sd_train=sd, failed=0)
    rows, keep = [], {}
    if group == "data":
        return [{**base, "arm": "data", "sampler": "data", **stats(cfg, D, s)}]
    if group in FITS:
        try:
            info, chain, diff, n_diff = FITS[group](cfg, s, seed, ser, Ls, base)
        except FloatingPointError as exc:
            print(f"  [E134] s={s} seed={seed} {group} FAILED: {exc}", flush=True)
            return [{**base, "arm": group, "sampler": "fit", "failed": 1, "error": str(exc)}]
        for sampler, fn, n in (("chain", chain, n_chain), ("diffusion", diff, n_diff)):
            t0 = time.time()
            Y = fn(rng_for("e134-gen", group, sampler, s, seed), n)
            rows.append({**base, **info, "arm": group, "sampler": sampler, "gen_wall": time.time() - t0, **stats(cfg, Y, s)})
            keep[sampler] = Y[:int(cfg["n_keep"])].astype(np.float32) if sampler == "chain" else Y.astype(np.float32)
    else:
        A = views(ser["train"], s, True)
        arms = (("boot1", 1), ("boot2", 2), ("boot3", 3)) if group == "boot" else (("ar1", 1), ("ar2", 2))
        for arm, p in arms:
            t0 = time.time()
            rng = rng_for("e134-gen", arm, s, seed)
            Y = gen_boot(cfg, A, D, Ls, p, rng) if group == "boot" else gen_ar(A, D, Ls, p, rng)
            rows.append({**base, "arm": arm, "sampler": "chain", "gen_wall": time.time() - t0, **stats(cfg, Y, s)})
            keep[arm] = Y[:int(cfg["n_keep"])].astype(np.float32)
    np.savez_compressed(ensure_dir(Path(out) / "samples") / f"s{s}_seed{seed}_{group}.npz", **keep)
    print(f"  [E134] s={s} seed={seed} {group}: " + " ".join(
        f"{r['arm']}/{r['sampler']} F4={float(r['F4'].split(';')[0]):.2f}" for r in rows), flush=True)
    return rows


FITS = {"nk1": _nk1, "nk2": _nk2, "nk1w": lambda *a: _nk1_windows(*a, em=False),
        "nk1em": lambda *a: _nk1_windows(*a, em=True), "nk2w": lambda *a: _nk2_windows(*a, em=False),
        "nk2em": lambda *a: _nk2_windows(*a, em=True)}


def part_cells(cfg, out, workers):
    pair_steps = {int(x) for x in cfg["pair_em_steps"]}
    cells = [(cfg, int(s), int(seed), g, str(out)) for g in GROUPS for s in cfg["steps"] for seed in cfg["seeds"]
             if g not in PAIR_WINDOW_GROUPS or int(s) in pair_steps]
    print(f"  cells: {len(cells)}", flush=True)
    write_csv(Path(out) / "e134.csv", run_cells(cells, _cell, workers, out, "e134.csv",
                                                key=lambda c: f"s{c[1]}_seed{c[2]}_{c[3]}"))


def main() -> None:
    parser = experiment_parser("e134_turbulence", "Lagrangian turbulence: our kernels vs the best chains (TURB-Lagr)")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"cells": ("turbulence cells", lambda c, o: part_cells(c, o, w))}
    if args.list_parts:
        print("\n".join(parts)); return
    selected = select_parts(parts, args.only)
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected) if args.only else "all"
    resolved = {"quick": args.quick, "parts": list(selected), "overrides": args.set, **cfg}
    write_json(out / f"params_{tag}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(cfg, out)


if __name__ == "__main__":
    main()
