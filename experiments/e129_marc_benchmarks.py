#!/usr/bin/env python
"""E129 — Marc's comparison on Jerome's benchmarks: fGn near H = 1/2 and real calcium (naturally non-Markov data).

The four arms of E125 on two other families:
    D = diffusion fit + diffusion sampler      A = direct fit + chain
    P = direct fit + diffusion sampler          X = diffusion fit + chain
fGn (clean windows): direct = maximum likelihood on the clean windows (E58's clean fit), diffusion = EM on the windows
noised once at one of the twelve levels (E83's groups, the paper's protocol). Calcium (measured): direct = E96's frozen
kernel (EM at the instrument noise), diffusion = EM on the windows noised once more at one of the twelve levels.

Parts
-----
cells   fGn (H x seed x fit) and calcium (dataset x seed x fit) cells, plus one reference row per calcium (dataset,
        seed) -> e129.csv, samples/*.npz

PREDECLARED in experiments/registry/E129.json (G1-G3, P1-P5, R1, D1-D3) before this file was written.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dwell_stats as ds  # noqa: E402
import e03_baselines as e03  # noqa: E402
import e56_kernel_families as e56  # noqa: E402
import e58_clean_kernel as e58  # noqa: E402
import e83_fgn as e83  # noqa: E402
import e88_spikefinder as e88  # noqa: E402
import e109_generation_paper as e109  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score import ancestral as an  # noqa: E402
from markov_score.bp_grid import grid_bp_batch, make_grid  # noqa: E402
from markov_score.em import clean_statistics, fit_em  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

T_SCHEDULE = e83.T_SCHEDULE
FITS = ("direct", "diffusion")
SAMPLERS = ("diffusion", "chain")
ARM = {("diffusion", "diffusion"): "D", ("direct", "chain"): "A", ("direct", "diffusion"): "P",
       ("diffusion", "chain"): "X"}

SETTINGS = dict(
    e83.SETTINGS, hurst_b=(0.4, 0.45, 0.5, 0.55, 0.6), n_fgn=2048, seeds_fgn=tuple(range(8)),
    calcium_sets=tuple(range(1, 11)), seeds_calcium=(0, 1, 2, 3), n_calcium=512, families=("fgn", "calcium"),
    energy_hidden=16, energy_lr=1e-2, energy_inner=10, energy_ladder=e56.LADDER, e_half_width=8.0, e_grid_size=401,
    n_seq=64, seq_len=512, acf_lags=64, kde_bw=0.2, gen_steps=400, t_min=0.005, t_max=3.0, e96_overrides={},
    spikefinder_dir=os.environ.get("MSD_SPIKEFINDER_DIR",
                                   str(Path.home() / "msd-icml" / "data" / "spikefinder" / "train" / "spikefinder.train")))
QUICK = dict(e83.QUICK, hurst_b=(0.6,), n_fgn=32, seeds_fgn=(0,), calcium_sets=(7,), seeds_calcium=(0,), n_calcium=16,
             energy_hidden=8, energy_ladder=(2, 4), e_grid_size=141, n_seq=4, seq_len=64, acf_lags=16, gen_steps=20,
             e96_overrides=dict(energy_ladder=(2, 4), grid_size=141, energy_hidden=8))


# ============================================================================================ shared

def ladder(cfg):
    return np.geomspace(cfg["t_max"], cfg["t_min"], int(cfg["gen_steps"]) + 1)


def stats_row(cfg, Y) -> dict:
    Y = np.asarray(Y, float)
    z = (Y - Y.mean()) / Y.std()
    return {"mean": float(Y.mean()), "var": float(Y.var()), "skew": float(np.mean(z ** 3)),
            "q01": float(np.quantile(Y, 0.01)), "q99": float(np.quantile(Y, 0.99)), "n_seq": int(len(Y)),
            "seq_len": int(Y.shape[1]), "acf": ";".join(f"{x:.6f}" for x in ds.acf(Y, cfg["acf_lags"]))}


def energy0(cfg, tag, *key):
    from markov_score.energy_kernel import NeuralEnergyKernel
    s = int(rng_for(tag, *key).integers(0, 2**31 - 1))
    return NeuralEnergyKernel.init(hidden=int(cfg["energy_hidden"]), seed=s, half_width=cfg["e_half_width"],
                                   lr=cfg["energy_lr"], n_inner=cfg["energy_inner"], device="cpu", fresh_on_reject=True)


def select(saved, score):
    curve, best, best_v = {}, None, np.inf
    for it in sorted(saved):
        try:
            v = float(score(saved[it]))
        except FloatingPointError:
            v = np.inf
        curve[it] = v
        if v < best_v:
            best, best_v = it, v
    if best is None:
        raise FloatingPointError("every checkpoint lost mass on the validation set")
    return best, best_v, curve


def fit_info(saved, best, best_v, curve, t0):
    kb = saved[best]
    return kb, dict(checkpoint=int(best), at_cap=int(best == max(saved)), val=best_v, fit_wall=time.time() - t0,
                    val_curve=";".join(f"{a}:{b:.6f}" for a, b in sorted(curve.items())),
                    theta=";".join(f"{x:.10g}" for x in np.asarray(kb.theta, float).ravel()),
                    n_params=int(np.asarray(kb.theta).size))


def run_samplers(cfg, base, lk, sample_fn, tag, out, keyname):
    rows, keep = [], {}
    for sampler in SAMPLERS:
        t0 = time.time()
        Y = sample_fn(sampler, rng_for("e129-gen", *tag, sampler))
        keep[sampler] = Y.astype(np.float32)
        rows.append({**base, "kind": "gen", "sampler": sampler, "arm": ARM[(base["fit"], sampler)],
                     "gen_wall": time.time() - t0, **stats_row(cfg, Y)})
    np.savez_compressed(ensure_dir(Path(out) / "samples") / f"{keyname}.npz", **keep)
    a = [r for r in rows]
    print(f"  [E129] {keyname}: " + " ".join(f"{r['arm']} var={r['var']:.3f} C1={float(r['acf'].split(';')[1]):.3f}"
                                             for r in a), flush=True)
    return rows


# ============================================================================================ fGn

def _risk(lk, grid, w, bundle) -> float:
    pairs = [e03._sq(grid_bp_batch(grid, w, lk, X, *alpha_delta(t))[0], m_ref, X, t, e03.REGIONS["all"])
             for t, (X, m_ref) in bundle.items()]
    return float(e03._risk(pairs))


def _fgn_cell(cfg, H, seed, fit, out):
    n = int(cfg["n_fgn"])
    val, test = e83.bundle(cfg, "val", H, seed), e83.bundle(cfg, "test", H, seed)
    base = dict(family="fgn", hurst=H, k=-1, seed=seed, n=n, fit=fit, val_bundle=e03._bundle_hash(val),
                test_bundle=e03._bundle_hash(test))
    A = e83.sample(H, rng_for("e83-train", H, seed, n), n)
    grid, w = make_grid(cfg["e_half_width"], int(cfg["e_grid_size"]))
    ck = tuple(int(c) for c in cfg["energy_ladder"])
    k0 = energy0(cfg, "e129-energy-init", H, seed)
    t0 = time.time()
    if fit == "direct":
        saved, _ = e58.fit_clean_ladder(k0, grid, clean_statistics(grid, A), set(ck))
    else:
        _, _, saved = fit_em(k0, grid, w, e83.groups(A, H, seed), n_iters=max(ck), tol=1e-12, checkpoints=set(ck))
    best, best_v, curve = select(saved, lambda k: _risk(k.log_transition_matrix(grid), grid, w, val))
    kb, info = fit_info(saved, best, best_v, curve, t0)
    lk = kb.log_transition_matrix(grid)
    rows = [{**base, "kind": "fit", "failed": 0, **info, "test_risk": _risk(lk, grid, w, test)}]
    normal = -0.5 * grid ** 2 - 0.5 * np.log(2.0 * np.pi)
    m, L = int(cfg["n_seq"]), int(cfg["seq_len"])

    def sample_fn(sampler, rng):
        if sampler == "chain":
            return an.sample_grid_chain(lk, normal, grid, w, m, L, rng)
        return e109.generate(e109.grid_pm(grid, w, lk, None), (m, L), ladder(cfg), rng)

    return rows + run_samplers(cfg, base, lk, sample_fn, ("fgn", H, seed), out, f"fgn_H{H:.2f}_s{seed}_{fit}")


# ============================================================================================ calcium

_CAL: dict = {}


def calcium(cfg, k, seed):
    import e96_spikefinder_arms as e96
    c96 = dict(e96.SETTINGS, data_dir=cfg["spikefinder_dir"], **cfg["e96_overrides"])
    if k not in _CAL:
        _CAL.clear()
        _CAL[k] = e88.load_dataset(c96, k)
    neurons = _CAL[k]
    return c96, neurons, e88.split(c96, k, seed, neurons)


def groups_diffusion(W, S, k, seed):
    idx = np.array_split(rng_for("e129-diff-split", k, seed).permutation(len(W)), len(T_SCHEDULE))
    noise = rng_for("e129-diff-noise", k, seed)
    out = []
    for t, ix in zip(T_SCHEDULE, idx):
        al, de = alpha_delta(t)
        X = al * W[ix] + np.sqrt(de) * noise.standard_normal(W[ix].shape)
        for s in np.unique(S[ix]):
            j = S[ix] == s
            out.append((X[j], al, al * al * s * s + de))
    return out


def _calcium_cell(cfg, k, seed, fit, out):
    from markov_score.energy_kernel import NeuralEnergyKernel
    n = int(cfg["n_calcium"])
    c96, neurons, sp = calcium(cfg, k, seed)
    W, S = e88.train_set(c96, k, seed, n, sp)
    Wv, Sv = sp["val"]
    Wt, St = sp["test"]
    xi_v = e88.noises("e88-val-noise", k, seed, Wv.shape)
    xi_t = e88.noises("e88-test-noise", k, seed, Wt.shape)
    base = dict(family="calcium", hurst=np.nan, k=k, seed=seed, n=n, fit=fit)
    t0 = time.time()
    if fit == "direct":
        r = e109.frozen_kernel("calcium", k, seed, n)
        grid, w = make_grid(float(r["half_width"]), int(r["grid_size"]))
        kb = NeuralEnergyKernel.from_theta([float(x) for x in r["theta"].split(";")], int(r["hidden"]),
                                           float(r["half_width"]))
        info = dict(checkpoint=int(r["checkpoint"]), at_cap=int(r["at_cap"]), val=np.nan, fit_wall=0.0, val_curve="",
                    theta=r["theta"], n_params=int(r["n_params"]), frozen_dsm=float(r["frozen_dsm"]),
                    source=f"frozen {r['source']}")
    else:
        grid, w = make_grid(c96["half_width"], int(c96["grid_size"]))
        ck = e88._ladder(c96, "energy")
        _, _, saved = fit_em(e88._kernel0(c96, "energy", k, seed, n), grid, w, groups_diffusion(W, S, k, seed),
                             n_iters=max(ck), tol=1e-12, checkpoints=set(ck))
        best, best_v, curve = select(saved, lambda kk: np.mean(list(e88.kernel_dsm(
            kk.log_transition_matrix(grid), grid, w, Wv, Sv, xi_v).values())))
        kb, info = fit_info(saved, best, best_v, curve, t0)
        info["source"] = "fit"
    lk = kb.log_transition_matrix(grid)
    test_dsm = float(np.mean(list(e88.kernel_dsm(lk, grid, w, Wt, St, xi_t).values())))
    rows = [{**base, "kind": "fit", "failed": 0, **info, "test_dsm": test_dsm}]
    mu = ds.empirical_log_mu(grid, w, W, cfg["kde_bw"])
    m, L = int(cfg["n_seq"]), int(cfg["seq_len"])

    def sample_fn(sampler, rng):
        Sq = S[rng.integers(0, len(S), m)]
        if sampler == "chain":
            a = an.sample_grid_chain(lk, mu, grid, w, m, L, rng)
            return a + Sq[:, None] * rng.standard_normal(a.shape)
        return e109.generate(e109.measured_pm(grid, w, lk, Sq, mu), (m, L), ladder(cfg), rng)

    return rows + run_samplers(cfg, base, lk, sample_fn, ("calcium", k, seed), out, f"calcium_k{k}_s{seed}_{fit}")


def _calcium_ref(cfg, k, seed):
    c96, neurons, sp = calcium(cfg, k, seed)
    clip = e88.clip_level(c96)
    L = int(cfg["seq_len"])
    R = [np.clip(e88.windows(neurons[i]["F"], L), -clip, clip) for i in sp["test_ids"]]
    R = np.concatenate([r for r in R if len(r)]) if any(len(r) for r in R) else np.zeros((0, L))
    row = dict(family="calcium", hurst=np.nan, k=k, seed=seed, n=-1, fit="ref", kind="ref", failed=0)
    return [{**row, **(stats_row(cfg, R) if len(R) else {"n_seq": 0})}]


# ============================================================================================ cells

def _cell(args):
    cfg, fam, key, seed, fit, out = args
    try:
        if fam == "fgn":
            return _fgn_cell(cfg, key, seed, fit, out)
        if fit == "ref":
            return _calcium_ref(cfg, key, seed)
        return _calcium_cell(cfg, key, seed, fit, out)
    except FloatingPointError as exc:
        print(f"  [E129] {fam} {key} s={seed} {fit} FAILED: {exc}", flush=True)
        return [dict(family=fam, hurst=key if fam == "fgn" else np.nan, k=key if fam == "calcium" else -1, seed=seed,
                     fit=fit, kind="fit", failed=1, error=str(exc))]


def part_cells(cfg, out, workers):
    cells = []
    if "fgn" in cfg["families"]:
        cells += [(cfg, "fgn", float(H), s, "diffusion", str(out)) for H in cfg["hurst_b"] for s in cfg["seeds_fgn"]]
    if "calcium" in cfg["families"]:
        cells += [(cfg, "calcium", int(k), s, "diffusion", str(out)) for k in cfg["calcium_sets"]
                  for s in cfg["seeds_calcium"]]
    if "fgn" in cfg["families"]:
        cells += [(cfg, "fgn", float(H), s, "direct", str(out)) for H in cfg["hurst_b"] for s in cfg["seeds_fgn"]]
    if "calcium" in cfg["families"]:
        cells += [(cfg, "calcium", int(k), s, f, str(out)) for f in ("direct", "ref") for k in cfg["calcium_sets"]
                  for s in cfg["seeds_calcium"]]
    print(f"  cells: {len(cells)}", flush=True)
    write_csv(Path(out) / "e129.csv", run_cells(cells, _cell, workers, out, "e129.csv",
                                                key=lambda c: f"{c[1]}_{c[2]}_s{c[3]}_{c[4]}"))


def main() -> None:
    parser = experiment_parser("e129_marc_benchmarks", "Marc's comparison on fGn near 1/2 and real calcium")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"cells": ("fGn and calcium cells", lambda c, o: part_cells(c, o, w))}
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
