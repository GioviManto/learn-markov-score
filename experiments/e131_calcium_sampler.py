#!/usr/bin/env python
"""E131 — is the diffusion sampler's start the cause of E129's calcium result?

E129 (read 20 Dec 2026): on real calcium the paper's sampler, run with a frozen first-order kernel, keeps 0.63 of the
kernel's own chain variance, and the largest effects sit in the datasets where the model's law at T = 3 is far from the
sampler's N(0, I) start along the all-ones direction (kappa = 1 + alpha_3^2 L Var(ybar) of 2.0-3.0). Here the same kernels
are sampled with three changes, one at a time:

    t3         E129's sampler (N(0, I) at T = 3, 400 geometric steps to 0.005), rerun with E129's random stream on seed 0 (G2)
    exact      the same ladder, started from the model's own law at T = 3: a chain sample with measurement noise, noised
    t6         N(0, I) at T = 6, 444 geometric steps to 0.005 (E129's ratio between consecutive levels)
    steps1600  N(0, I) at T = 3 with 1600 steps (direct fit, seed 0)
    chain      E129's ancestral chain plus measurement noise, with E129's random stream (every seed: gate G2 and the A/X arms)

Kernels: direct = E96's frozen energy kernel (E109_inputs, as E129); diffusion = E129's EM-through-diffusion fit rebuilt
from its frozen theta (outputs/E131_inputs/e129_calcium_fits.csv, a verbatim copy of E129's fit rows).

Parts
-----
cells   every (dataset, seed, fit, sampler) run -> e131.csv, samples/*.npz

PREDECLARED in experiments/registry/E131.json (G1-G4, P1-P5, R1, D1-D3) before this file was written.

    python experiments/e131_calcium_sampler.py --quick --output-dir outputs/E131_quick --workers 2
"""
from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dwell_stats as ds  # noqa: E402
import e88_spikefinder as e88  # noqa: E402
import e109_generation_paper as e109  # noqa: E402
import e129_marc_benchmarks as e129  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score import ancestral as an  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
E129_FITS = ROOT / "outputs" / "E131_inputs" / "e129_calcium_fits.csv"
SAMPLERS = ("steps1600", "t3", "exact", "t6", "chain")              # slowest first

SETTINGS = dict(
    calcium_sets=tuple(range(1, 11)), seeds=(0, 1, 2, 3), fits=("direct", "diffusion"), samplers=SAMPLERS, n=512,
    n_seq=64, seq_len=512, acf_lags=64, kde_bw=0.2, t_min=0.005, t3=3.0, steps3=400, t6=6.0, steps6=444,
    steps_long=1600, long_seeds=(0,), long_fits=("direct",), t3_seeds=(0,), e96_overrides={},
    spikefinder_dir=e129.SETTINGS["spikefinder_dir"])
QUICK = dict(calcium_sets=(7,), seeds=(0,), n_seq=4, seq_len=64, acf_lags=16, steps3=10, steps6=11,
             steps_long=40, e96_overrides=dict(n_val=48, n_test=64))


def ladder(t_max: float, steps: int, t_min: float) -> np.ndarray:
    return np.geomspace(t_max, t_min, int(steps) + 1)


def generate_from(pm, x0: np.ndarray, lad, rng) -> np.ndarray:
    """e109.generate (E64's sampler) started at a given x0 instead of a fresh N(0, I) draw."""
    lv = sorted((float(t) for t in lad), reverse=True)
    x = np.array(x0, float)
    for hi, lo in zip(lv[:-1], lv[1:]):
        x = an.bridge_step(x, pm(x, hi), hi, lo, rng)
    return pm(x, lv[-1])


def frozen_diffusion_row(k: int, seed: int, n: int) -> dict:
    csv.field_size_limit(sys.maxsize)
    with E129_FITS.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["fit"] == "diffusion" and int(r["k"]) == k and int(r["seed"]) == seed
                and int(r["n"]) == n]
    if len(rows) != 1:
        raise SystemExit(f"E131_inputs has {len(rows)} diffusion fits for k={k} seed={seed} n={n}")
    return rows[0]


def setup(cfg, k: int, seed: int, fit: str) -> dict:
    """The kernel, the training windows' sigmas and first-site law exactly as E129's _calcium_cell."""
    from markov_score.energy_kernel import NeuralEnergyKernel
    n = int(cfg["n"])
    c96, neurons, sp = e129.calcium(dict(cfg, spikefinder_dir=cfg["spikefinder_dir"]), k, seed)
    W, S = e88.train_set(c96, k, seed, n, sp)
    if fit == "direct":
        r = e109.frozen_kernel("calcium", k, seed, n)
        grid, w = make_grid(float(r["half_width"]), int(r["grid_size"]))
        kb = NeuralEnergyKernel.from_theta([float(x) for x in r["theta"].split(";")], int(r["hidden"]),
                                           float(r["half_width"]))
        frozen = float(r["frozen_dsm"])
    else:
        r = frozen_diffusion_row(k, seed, n)
        grid, w = make_grid(c96["half_width"], int(c96["grid_size"]))
        kb = NeuralEnergyKernel.from_theta([float(x) for x in r["theta"].split(";")], int(c96["energy_hidden"]),
                                           float(c96["half_width"]))
        frozen = float(r["test_dsm"])
    lk = kb.log_transition_matrix(grid)
    mu = ds.empirical_log_mu(grid, w, W, cfg["kde_bw"])
    return dict(c96=c96, sp=sp, W=W, S=S, grid=grid, w=w, lk=lk, mu=mu, frozen=frozen)


def test_dsm(D, k, seed) -> float:
    Wt, St = D["sp"]["test"]
    xi_t = e88.noises("e88-test-noise", k, seed, Wt.shape)
    return float(np.mean(list(e88.kernel_dsm(D["lk"], D["grid"], D["w"], Wt, St, xi_t).values())))


def sample(cfg, D, k, seed, fit, sampler) -> np.ndarray:
    grid, w, lk, mu, S = D["grid"], D["w"], D["lk"], D["mu"], D["S"]
    m, L = int(cfg["n_seq"]), int(cfg["seq_len"])
    if sampler in ("chain", "t3"):                                     # E129's own random streams
        rng = rng_for("e129-gen", "calcium", k, seed, "chain" if sampler == "chain" else "diffusion")
    else:
        rng = rng_for("e131-gen", k, seed, fit, sampler)
    Sq = S[rng.integers(0, len(S), m)]
    if sampler == "chain":
        a = an.sample_grid_chain(lk, mu, grid, w, m, L, rng)
        return a + Sq[:, None] * rng.standard_normal(a.shape)
    pm = e109.measured_pm(grid, w, lk, Sq, mu)
    if sampler == "t3":
        return e109.generate(pm, (m, L), ladder(cfg["t3"], cfg["steps3"], cfg["t_min"]), rng)
    if sampler == "t6":
        return e109.generate(pm, (m, L), ladder(cfg["t6"], cfg["steps6"], cfg["t_min"]), rng)
    if sampler == "steps1600":
        return e109.generate(pm, (m, L), ladder(cfg["t3"], cfg["steps_long"], cfg["t_min"]), rng)
    if sampler == "exact":
        a = an.sample_grid_chain(lk, mu, grid, w, m, L, rng)
        y = a + Sq[:, None] * rng.standard_normal(a.shape)
        al, de = alpha_delta(float(cfg["t3"]))
        x0 = al * y + math.sqrt(de) * rng.standard_normal(y.shape)
        return generate_from(pm, x0, ladder(cfg["t3"], cfg["steps3"], cfg["t_min"]), rng)
    raise ValueError(sampler)


def stats(cfg, Y) -> dict:
    Y = np.asarray(Y, float)
    row = e129.stats_row(dict(acf_lags=int(cfg["acf_lags"])), Y)
    row.update(between=float(Y.mean(axis=1).var()), within=float(Y.var(axis=1).mean()))
    return row


def _cell(args):
    cfg, k, seed, fit, sampler, out = args
    t0 = time.time()
    base = dict(family="calcium", k=k, seed=seed, n=int(cfg["n"]), fit=fit, sampler=sampler)
    try:
        D = setup(cfg, k, seed, fit)
        row = dict(base, failed=0, frozen_dsm=D["frozen"])
        if sampler == "chain":
            row["test_dsm"] = test_dsm(D, k, seed)
        t1 = time.time()
        Y = sample(cfg, D, k, seed, fit, sampler)
        row.update(stats(cfg, Y), gen_wall=time.time() - t1, wall=time.time() - t0)
        np.save(ensure_dir(Path(out) / "samples") / f"calcium_k{k}_s{seed}_{fit}_{sampler}.npy", Y.astype(np.float32))
        print(f"  [E131] k={k} s={seed} {fit:9s} {sampler:9s} var={row['var']:.3f} between={row['between']:.3f} "
              f"({row['wall']:.0f}s)", flush=True)
        return [row]
    except FloatingPointError as exc:
        print(f"  [E131] k={k} s={seed} {fit} {sampler} FAILED: {exc}", flush=True)
        return [dict(base, failed=1, error=str(exc))]


def runs(cfg) -> list:
    out = []
    for sampler in cfg["samplers"]:
        for fit in cfg["fits"]:
            for k in cfg["calcium_sets"]:
                for s in cfg["seeds"]:
                    if sampler == "steps1600" and (fit not in cfg["long_fits"] or s not in cfg["long_seeds"]):
                        continue
                    if sampler == "t3" and s not in cfg["t3_seeds"]:
                        continue
                    out.append((int(k), int(s), fit, sampler))
    return out


def part_cells(cfg, out, workers) -> None:
    cells = [(cfg, k, s, f, smp, str(out)) for k, s, f, smp in runs(cfg)]
    print(f"  cells: {len(cells)}", flush=True)
    write_csv(Path(out) / "e131.csv", run_cells(cells, _cell, workers, out, "e131.csv",
                                                key=lambda c: f"k{c[1]}_s{c[2]}_{c[3]}_{c[4]}"))


def main() -> None:
    parser = experiment_parser("e131_calcium_sampler", "The diffusion sampler's start on real calcium")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"cells": ("calcium sampler runs", lambda c, o: part_cells(c, o, w))}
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
