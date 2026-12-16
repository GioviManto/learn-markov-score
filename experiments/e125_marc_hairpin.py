#!/usr/bin/env python
"""E125 — Marc's question: does generating by diffusion with our kernel capture anything that the kernel fitted
directly, without diffusion, and run as a Markov chain, does not?

Two fits of the paper's energy kernel (337 parameters) on the same measured windows:
    direct     EM at the instrument noise only (Baum-Welch; E98's fit),
    diffusion  EM on the windows noised once more at one of the paper's twelve levels;
and two samplers for each fitted kernel:
    diffusion  the paper's sampler (BP posterior mean of the measured process, 400 steps from t = 3),
    chain      a_1 from the first-site law, a_{k+1} ~ K(. | a_k), y = a + sigma z.
Arms: D = diffusion fit + diffusion sampler, A = direct fit + chain, P = direct + diffusion, X = diffusion fit + chain.

Datasets: real (E98's hairpin, 0.4 ms), real01 (the same recording at 0.1 ms, 128-site windows), twin (a synthetic
recording from E98's direct kernel, exactly first order), knob000/015/030/060 (a double well with a slow hidden barrier:
Markov at knob 0, over-dispersed dwells as the knob grows).

Parts
-----
check   G1 (E110's sequences), G2 (dwell code), G4 (post-processing, twin sigma), G6 (knob truth), the data and
        truth statistics of every dataset -> check.csv, check_g1.npz
cells   every (dataset, n, fit, seed) cell, and G5's refit -> e125.csv, samples/*.npz

PREDECLARED in experiments/registry/E125.json (G1-G6, P1-P6, R1-R2, D1-D3) before this file was written.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dwell_stats as ds  # noqa: E402
import e88_spikefinder as e88  # noqa: E402
import e98_hairpin as e98  # noqa: E402
import e109_generation_paper as e109  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score import ancestral as an  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402
from markov_score.em import fit_em  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

T_SCHEDULE = e98.T_SCHEDULE
KNOBS = {"knob000": 0.0, "knob015": 0.15, "knob030": 0.3, "knob060": 0.6}
DATASETS = ("real", "real01", "twin") + tuple(KNOBS)
FITS = ("direct", "diffusion")
SAMPLERS = ("diffusion", "chain")
ARM = {("diffusion", "diffusion"): "D", ("direct", "chain"): "A", ("direct", "diffusion"): "P",
       ("diffusion", "chain"): "X"}

SETTINGS = dict(
    e98.SETTINGS, datasets=DATASETS, sizes={"real": (934, 256), "real01": (934, 256), "twin": (934, 256),
                                            "knob000": (934,), "knob015": (934,), "knob030": (934,), "knob060": (934,)},
    seeds=tuple(range(8)), fits=FITS,
    L=32, stride=8, seq_len=2048, acf_lags=256, n_seq=32, kde_bw=0.2, q_pairs=((0.3, 0.7), (0.2, 0.8), (0.4, 0.6)),
    gen_steps=400, t_min=0.005, t_max=3.0, boot_draws=2000,
    real01=dict(step=1, L=128, stride=32, seq_len=8192, acf_lags=1024),
    twin=dict(n=256, seed=0, burn=2000, n_points=12500), truth_m=64, truth_len=16384,
    knob=dict(B=4.0, dt=0.01, sub=40, tau_h=2000.0, noise=0.4, n_points=12500, burn=5000),
    g1=dict(m=16, L=2048), g2=dict(p_lo=1 / 60, p_hi=1 / 75, noise=0.2, steps=1_000_000, tol=0.03),
    check_datasets=DATASETS, g5=True)
SLOW_FIRST = ("real01", "real", "twin") + tuple(KNOBS)
QUICK = dict(e98.QUICK, datasets=("real", "real01", "knob060"), sizes={"real": (32,), "real01": (32,), "knob060": (32,)},
             seeds=(0,), seq_len=128, acf_lags=16, n_seq=4, gen_steps=20, boot_draws=20,
             real01=dict(step=1, L=64, stride=32, seq_len=256, acf_lags=32), truth_m=4, truth_len=512,
             knob=dict(B=4.0, dt=0.01, sub=40, tau_h=2000.0, noise=0.4, n_points=12500, burn=500),
             g1=dict(m=2, L=64), g2=dict(p_lo=1 / 60, p_hi=1 / 75, noise=0.2, steps=200_000, tol=0.08),
             check_datasets=("real", "twin", "knob030"), g5=False)


# ============================================================================================ data

def postprocess(y_raw: np.ndarray, cfg) -> dict:
    """E98's load() after the column is read: standardise on the training block, sigma, clip, split (bit for bit)."""
    y = np.asarray(y_raw, float)
    n = len(y)
    a, b = int(cfg["frac_train"] * n), int((cfg["frac_train"] + cfg["frac_val"]) * n)
    m, s = float(y[:a].mean()), float(y[:a].std())
    z = (y - m) / s
    sigma = e88.noise_sd(z[:a])
    c = e98.clip_level(cfg)
    return dict(train=np.clip(z[:a], -c, c), val=np.clip(z[a:b], -c, c), test=np.clip(z[b:], -c, c),
                sigma=float(sigma), n_points=n, mean_nm=m, sd_nm=s, clipped=float(np.mean(np.abs(z) >= c)))


def raw_column(cfg, step: int) -> np.ndarray:
    d = Path(cfg["data_dir"])
    X = np.loadtxt(d / "20R55_4T.trajectories")
    F = np.atleast_1d(np.loadtxt(d / "20R55_4T.forces"))
    return X[:: int(step), int(np.flatnonzero(np.isclose(F, float(cfg["force"])))[0])]


def direct_kernel_frozen(seed: int, n: int):
    """E98's direct energy kernel of one cell, as E109/E110 use it (E109_inputs/kernels.csv)."""
    from markov_score.energy_kernel import NeuralEnergyKernel
    r = e109.frozen_kernel("hairpin", 0, seed, n)
    kern = NeuralEnergyKernel.from_theta([float(x) for x in r["theta"].split(";")], int(r["hidden"]),
                                         float(r["half_width"]))
    return kern, r


def simulate_knob(kcfg, kappa: float, m: int, n: int, rng) -> np.ndarray:
    """m independent recordings of n steps of the hidden coordinate x (after kcfg['burn'] steps of burn-in)."""
    B, dt, sub = float(kcfg["B"]), float(kcfg["dt"]), int(kcfg["sub"])
    a = np.exp(-1.0 / float(kcfg["tau_h"]))
    x, h = np.ones(m), rng.standard_normal(m)
    out = np.empty((m, n))
    sq = np.sqrt(2.0 * dt)
    for i in range(int(kcfg["burn"]) + n):
        b = B * np.maximum(0.2, 1.0 + kappa * h)
        for _ in range(sub):
            x = x - dt * b * 4.0 * x * (x * x - 1.0) + sq * rng.standard_normal(m)
        h = a * h + np.sqrt(1.0 - a * a) * rng.standard_normal(m)
        if i >= int(kcfg["burn"]):
            out[:, i - int(kcfg["burn"])] = x
    return out


_DATA: dict = {}


def dataset(cfg, name: str) -> dict:
    """Standardised blocks, sigma and geometry of one dataset; for synthetic ones also the truth (in the same units)."""
    if name in _DATA:
        return _DATA[name]
    geo = dict(L=int(cfg["L"]), stride=int(cfg["stride"]), seq_len=int(cfg["seq_len"]), acf_lags=int(cfg["acf_lags"]))
    truth = None
    if name == "real":
        data = dict(e98.load(cfg))
    elif name == "real01":
        r = cfg["real01"]
        data = dict(e98.load(dict(cfg, step=int(r["step"]))))
        geo = dict(L=int(r["L"]), stride=int(r["stride"]), seq_len=int(r["seq_len"]), acf_lags=int(r["acf_lags"]))
    elif name == "twin":
        tw = cfg["twin"]
        real = e98.load(cfg)
        kern, _ = direct_kernel_frozen(int(tw["seed"]), int(tw["n"]))
        grid, w = make_grid(cfg["half_width"], int(cfg["grid_size"]))
        lk = kern.log_transition_matrix(grid)
        mu = ds.empirical_log_mu(grid, w, real["train"], cfg["kde_bw"])
        rng = rng_for("e125-twin")
        a = an.sample_grid_chain(lk, mu, grid, w, 1, int(tw["burn"]) + int(tw["n_points"]), rng)[0, int(tw["burn"]):]
        y = a + real["sigma"] * rng.standard_normal(a.shape)
        data = postprocess(y, cfg)
        trng = rng_for("e125-twin-truth")
        A = an.sample_grid_chain(lk, mu, grid, w, int(cfg["truth_m"]), int(tw["burn"]) + int(cfg["truth_len"]), trng)
        Yt = A[:, int(tw["burn"]):] + real["sigma"] * trng.standard_normal((int(cfg["truth_m"]), int(cfg["truth_len"])))
        truth = (Yt - data["mean_nm"]) / data["sd_nm"]
        data["sigma_gen"] = float(real["sigma"] / data["sd_nm"])
    elif name in KNOBS:
        kc, kappa = cfg["knob"], KNOBS[name]
        x = simulate_knob(kc, kappa, 1, int(kc["n_points"]), rng_for("e125-knob", kappa))[0]
        mx, sx = float(x.mean()), float(x.std())
        rng = rng_for("e125-knob-noise", kappa)
        data = postprocess((x - mx) / sx + float(kc["noise"]) * rng.standard_normal(x.shape), cfg)
        trng = rng_for("e125-knob-truth", kappa)
        Xt = simulate_knob(kc, kappa, int(cfg["truth_m"]), int(cfg["truth_len"]), trng)
        Yt = (Xt - mx) / sx + float(kc["noise"]) * trng.standard_normal(Xt.shape)
        truth = (Yt - data["mean_nm"]) / data["sd_nm"]
        data["truth_hidden"] = (Xt - mx) / sx
        data["sigma_gen"] = float(kc["noise"] / data["sd_nm"])
    else:
        raise ValueError(name)
    out = {**data, **geo, "name": name, "truth": truth}
    _DATA[name] = out
    return out


def pool(D) -> np.ndarray:
    z, L, st = D["train"], D["L"], D["stride"]
    return np.stack([z[i: i + L] for i in range(0, len(z) - L + 1, st)])


def blocks(z, L) -> np.ndarray:
    m = len(z) // L
    return z[: m * L].reshape(m, L)


def train_set(D, seed, n) -> np.ndarray:
    P = pool(D)
    return P[rng_for("e98-train", seed, n).permutation(len(P))[: int(n)]]       # E98's draw (identical at L = 32)


def scored(cfg, D, part, seed):
    W = np.tile(blocks(D[part], D["L"]), (int(cfg[f"n_rep_{part}"]), 1))
    rng = rng_for(f"e98-{part}-noise", seed)
    return W, {t: rng.standard_normal(W.shape) for t in T_SCHEDULE}


def thresholds(cfg, D):
    return [(q0, q1, float(np.quantile(D["train"], q0)), float(np.quantile(D["train"], q1))) for q0, q1 in cfg["q_pairs"]]


def seq_stats(cfg, D, Y) -> dict:
    """Dwells at every threshold pair, C(r), mean and variance of measured-unit sequences Y (rows)."""
    row = {"mean": float(np.mean(Y)), "var": float(np.var(Y)), "n_seq": int(len(Y)), "seq_len": int(Y.shape[1])}
    for q0, q1, lo, hi in thresholds(cfg, D):
        row.update(ds.dwell_row(Y, lo, hi, tag=f"q{int(round(100 * q0))}_"))
    row["acf"] = ";".join(f"{x:.6f}" for x in ds.acf(Y, D["acf_lags"]))
    return row


# ============================================================================================ fits

def groups_direct(W, sigma):
    return e88.em_groups(W, np.full(len(W), sigma))


def groups_diffusion(W, sigma, name, seed, n):
    idx = np.array_split(rng_for("e125-diff-split", name, seed, n).permutation(len(W)), len(T_SCHEDULE))
    noise = rng_for("e125-diff-noise", name, seed, n)
    out = []
    for t, ix in zip(T_SCHEDULE, idx):
        al, de = alpha_delta(t)
        out.append((al * W[ix] + np.sqrt(de) * noise.standard_normal(W[ix].shape), al, al * al * sigma * sigma + de))
    return out


def fit(cfg, D, fit_kind, seed, n):
    """E98's energy fit (init, ladder, validation selection) on the given EM groups. Returns (kernel, info)."""
    grid, w = make_grid(cfg["half_width"], int(cfg["grid_size"]))
    W = train_set(D, seed, n)
    S = D["sigma"]
    groups = groups_direct(W, S) if fit_kind == "direct" else groups_diffusion(W, S, D["name"], seed, n)
    ck = tuple(int(c) for c in cfg["energy_ladder"])
    t0 = time.time()
    _, trace, saved = fit_em(e98._kernel0(cfg, "energy", seed, n), grid, w, groups, n_iters=max(ck), tol=1e-12,
                             checkpoints=set(ck))
    Wv, xi_v = scored(cfg, D, "val", seed)
    curve, best, best_v = {}, None, np.inf
    for it in sorted(saved):
        try:
            v = float(np.mean(list(e88.kernel_dsm(saved[it].log_transition_matrix(grid), grid, w, Wv,
                                                  np.full(len(Wv), S), xi_v).values())))
        except FloatingPointError:
            v = np.inf
        curve[it] = v
        if v < best_v:
            best, best_v = it, v
    if best is None:
        raise FloatingPointError("every checkpoint lost mass on the validation windows")
    kb = saved[best]
    return kb, dict(checkpoint=best, at_cap=int(best == max(saved)), n_train=len(W), fit_wall=time.time() - t0,
                    val_dsm=best_v, val_curve=";".join(f"{a}:{b:.6f}" for a, b in sorted(curve.items())),
                    theta=";".join(f"{x:.10g}" for x in np.asarray(kb.theta, float).ravel()), source="fit")


def kernel_for(cfg, D, fit_kind, seed, n):
    if D["name"] == "real" and fit_kind == "direct" and n == 256 and D["L"] == 32:
        kern, r = direct_kernel_frozen(seed, n)                         # E98's frozen fit of this very cell
        return kern, dict(checkpoint=int(r["checkpoint"]), at_cap=int(r["at_cap"]), n_train=n, fit_wall=0.0,
                          val_dsm=np.nan, val_curve="", theta=r["theta"], source=f"frozen {r['source']}")
    return fit(cfg, D, fit_kind, seed, n)


def test_dsm(cfg, D, log_k, grid, w, seed) -> float:
    Wt, xi_t = scored(cfg, D, "test", seed)
    return float(np.mean(list(e88.kernel_dsm(log_k, grid, w, Wt, np.full(len(Wt), D["sigma"]), xi_t).values())))


# ============================================================================================ samplers

def ladder(cfg):
    return np.geomspace(cfg["t_max"], cfg["t_min"], int(cfg["gen_steps"]) + 1)


def sample(cfg, D, log_k, grid, w, log_mu, sampler, rng, m, L) -> np.ndarray:
    S = np.full(m, D["sigma"])
    if sampler == "chain":
        a = an.sample_grid_chain(log_k, log_mu, grid, w, m, L, rng)
        return a + S[:, None] * rng.standard_normal(a.shape)
    return e109.generate(e109.measured_pm(grid, w, log_k, S, log_mu), (m, L), ladder(cfg), rng)


# ============================================================================================ cells

def _g5_cell(cfg):
    """G5: E98's cell (real, n = 256, seed 0) refitted by this driver; the reader compares with E98's frozen row."""
    D = dataset(cfg, "real")
    kb, info = fit(cfg, D, "direct", 0, 256)
    grid, w = make_grid(cfg["half_width"], int(cfg["grid_size"]))
    return [dict(dataset="real", n=256, seed=0, fit="g5", kind="G5", failed=0, checkpoint=info["checkpoint"],
                 test_dsm=test_dsm(cfg, D, kb.log_transition_matrix(grid), grid, w, 0), theta=info["theta"],
                 fit_wall=info["fit_wall"])]


def _cell(args):
    cfg, name, n, seed, fit_kind, out = args
    if fit_kind == "g5":
        return _g5_cell(cfg)
    D = dataset(cfg, name)
    base = dict(dataset=name, n=n, seed=seed, fit=fit_kind, sigma=D["sigma"], L_window=D["L"])
    try:
        kern, info = kernel_for(cfg, D, fit_kind, seed, n)
    except FloatingPointError as exc:
        print(f"  [E125] {name} n={n} s={seed} {fit_kind} FAILED: {exc}", flush=True)
        return [{**base, "kind": "fit", "failed": 1, "error": str(exc)}]
    grid, w = make_grid(cfg["half_width"], int(cfg["grid_size"]))
    lk = kern.log_transition_matrix(grid)
    mu = ds.empirical_log_mu(grid, w, D["train"], cfg["kde_bw"])
    rows = [{**base, "kind": "fit", "failed": 0, **info, "test_dsm": test_dsm(cfg, D, lk, grid, w, seed)}]
    keep = {}
    for sampler in SAMPLERS:
        t0 = time.time()
        Y = sample(cfg, D, lk, grid, w, mu, sampler, rng_for("e125-gen", name, n, seed, sampler), int(cfg["n_seq"]),
                   D["seq_len"])
        keep[sampler] = Y.astype(np.float32)
        rows.append({**base, "kind": "gen", "failed": 0, "sampler": sampler, "arm": ARM[(fit_kind, sampler)],
                     "gen_wall": time.time() - t0, **seq_stats(cfg, D, Y)})
        r = rows[-1]
        print(f"  [E125] {name} n={n} s={seed} {fit_kind:9s} {sampler:9s} arm {r['arm']} var={r['var']:.4f} "
              f"dwell30 lo/hi={r['q30_low_mean']:.1f}/{r['q30_high_mean']:.1f} ({r['gen_wall']:.0f}s)", flush=True)
    np.savez_compressed(ensure_dir(Path(out) / "samples") / f"{name}_n{n}_s{seed}_{fit_kind}.npz", **keep)
    return rows


def part_cells(cfg, out, workers):
    """Every dataset in one run (Giovanni, 16 Dec: one job per experiment), slowest cells first; G5's refit is a cell."""
    names = [d for d in SLOW_FIRST if d in cfg["datasets"]]
    cells = [(cfg, name, int(n), s, f, str(out)) for name in names for n in sorted(cfg["sizes"][name], reverse=True)
             for f in cfg["fits"] for s in cfg["seeds"]]
    if cfg["g5"] and "real" in names:
        cells.insert(len([c for c in cells if c[1] == "real01"]), (cfg, "real", 256, 0, "g5", str(out)))
    print(f"  {', '.join(names)}: {len(cells)} cells", flush=True)
    write_csv(Path(out) / "e125.csv", run_cells(cells, _cell, workers, out, "e125.csv",
                                                key=lambda c: f"{c[1]}_n{c[2]}_s{c[3]}_{c[4]}"))


# ============================================================================================ check

def g1_sequences(cfg) -> dict:
    """E110's hairpin pipeline at L = 2048 for seed 0, n = 256: the kernel by diffusion and as a chain."""
    import e110_long_sequences as e110
    c110 = dict(e110.SETTINGS, hairpin_dir=cfg["data_dir"])
    D = e109.SETUP["hairpin"](c110, "hairpin", 0, 0, 256)
    m, L = int(cfg["g1"]["m"]), int(cfg["g1"]["L"])
    lad = np.geomspace(c110["t_max"], c110["t_min"], int(c110["gen_steps"]) + 1)
    noise = lambda: rng_for("e110-gen-noise", "hairpin", 0, 0, 256, L)  # noqa: E731
    G = e109.generate(D["kernel_pm"](m), (m, L), lad, noise())
    C = e109._first(D["kernel_chain"](noise(), m, L))
    return {"kernel_L%d" % L: G, "kernel_chain_L%d" % L: C}


def g2_row(cfg) -> dict:
    g = cfg["g2"]
    rng = rng_for("e125-g2")
    n = int(g["steps"])
    u = rng.random(n)
    s = np.empty(n, dtype=np.int8)
    s[0] = 0
    for i in range(1, n):
        p = g["p_lo"] if s[i - 1] == 0 else g["p_hi"]
        s[i] = 1 - s[i - 1] if u[i] < p else s[i - 1]
    y = np.where(s == 0, -1.0, 1.0) + float(g["noise"]) * rng.standard_normal(n)
    a, b = ds.dwells(y, -0.5, 0.5)
    ok = (abs(a.mean() * g["p_lo"] - 1) < g["tol"]) and (abs(b.mean() * g["p_hi"] - 1) < g["tol"])
    return dict(kind="G2", low_mean=float(a.mean()), low_expected=1 / g["p_lo"], high_mean=float(b.mean()),
                high_expected=1 / g["p_hi"], n_low=len(a), n_high=len(b), ok=int(ok))


def part_check(cfg, out, workers=1):
    out = Path(out)
    rows = []
    t0 = time.time()
    g1 = g1_sequences(cfg)
    np.savez_compressed(out / "check_g1.npz", **g1)
    rows.append(dict(kind="G1", note="sequences in check_g1.npz; compared with E110's frozen samples by the reader",
                     wall=time.time() - t0))
    rows.append(g2_row(cfg))
    real = e98.load(cfg)
    pp = postprocess(raw_column(cfg, int(cfg["step"])), cfg)
    same = all(np.array_equal(pp[k], real[k]) for k in ("train", "val", "test")) and pp["sigma"] == real["sigma"]
    rows.append(dict(kind="G4_post", ok=int(same)))
    for name in cfg["check_datasets"]:
        D = dataset(cfg, name)
        lo_hi = thresholds(cfg, D)
        base = dict(dataset=name, sigma=D["sigma"], sigma_gen=D.get("sigma_gen", np.nan), L_window=D["L"],
                    pool=len(pool(D)), n_points=D["n_points"], thresholds=";".join(f"{x[2]:.6f},{x[3]:.6f}" for x in lo_hi))
        for part in ("train", "test"):
            Y = D[part][None, :]
            r = {**base, "kind": "data", "part": part, **seq_stats(cfg, D, Y)}
            a, b = ds.pooled_dwells(Y, lo_hi[0][2], lo_hi[0][3])
            for nm, d in (("low", a), ("high", b)):
                r[f"q30_{nm}_band_lo"], r[f"q30_{nm}_band_hi"] = ds.bootstrap_mean_band(d, int(cfg["boot_draws"]))
                r[f"q30_{nm}_dwells"] = ";".join(str(int(x)) for x in d)
            rows.append(r)
        if D["truth"] is not None:
            rows.append({**base, "kind": "truth", "part": "truth", **seq_stats(cfg, D, D["truth"])})
            if "truth_hidden" in D:
                rows.append({**base, "kind": "truth_hidden", "part": "truth",
                             "acf": ";".join(f"{x:.6f}" for x in ds.acf(D["truth_hidden"], 16))})
        print(f"  [E125 check] {name}: sigma={D['sigma']:.4f} sigma_gen={D.get('sigma_gen', np.nan):.4f}", flush=True)
    write_csv(out / "check.csv", rows)


def main() -> None:
    parser = experiment_parser("e125_marc_hairpin", "Diffusion against direct fitting on the hairpin")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"check": ("gates and reference statistics", lambda c, o: part_check(c, o, w)),
             "cells": ("fits and samplers of one dataset", lambda c, o: part_cells(c, o, w))}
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
