#!/usr/bin/env python
"""E128 — one DNA hairpin at 16 forces: scarce, nearly first-order real data, and the rates read off the learned kernels.

pymbar's optical-trap file holds the extension of hairpin 20R55/4T at 16 constant forces (12.35-14.41 pN). E98 used
13.24 pN. Here every force goes through E98's code unchanged (loader, windows, EM of the energy kernel, networks, lmmse,
test DSM), and each fitted kernel is also run as a chain to compare its dwell times with the force's held-out block.

Parts
-----
check   E98's data check at every force and the test blocks' dwell statistics -> check.csv
cells   (force, seed, n) x (energy, mlp, window, transformer, lmmse) -> e128.csv; forces chosen by --set group=fa|fb|fc|fd

PREDECLARED in experiments/registry/E128.json (G1-G3, P1-P4, D1-D3) before this file was written.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dwell_stats as ds  # noqa: E402
import e98_hairpin as e98  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score import ancestral as an  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

FORCES = (12.35, 12.55, 12.59, 12.77, 12.81, 13.02, 13.03, 13.20, 13.24, 13.25, 13.43, 13.44, 13.69, 13.94, 14.19, 14.41)
GROUPS = {"fa": FORCES[0:4], "fb": FORCES[4:8], "fc": FORCES[8:12], "fd": FORCES[12:16]}

SETTINGS = dict(e98.SETTINGS, group="fa", forces=None, seeds=tuple(range(8)), sizes=(934, 128, 32), arms=("energy",),
                nets=("transformer", "window", "mlp"), n_chain=32, chain_len=2048, kde_bw=0.2, q_lo=0.3, q_hi=0.7,
                acf_lags=64, boot_draws=2000)
QUICK = dict(e98.QUICK, forces=(13.24, 12.35), sizes=(32,), n_chain=4, chain_len=256, boot_draws=50)


def forces_of(cfg):
    return tuple(cfg["forces"]) if cfg.get("forces") else GROUPS[cfg["group"]]


def cfg_at(cfg, f):
    return dict(cfg, force=float(f))


def thresholds(cfg, data):
    return (float(np.quantile(data["train"], cfg["q_lo"])), float(np.quantile(data["train"], cfg["q_hi"])))


def chain_stats(cfg, data, theta, seed, n):
    """Dwell statistics and C(r) of the fitted kernel run as a chain plus the force's white noise."""
    from markov_score.energy_kernel import NeuralEnergyKernel
    grid, w = make_grid(cfg["half_width"], int(cfg["grid_size"]))
    kern = NeuralEnergyKernel.from_theta([float(x) for x in theta.split(";")], int(cfg["energy_hidden"]),
                                         float(cfg["half_width"]))
    lk = kern.log_transition_matrix(grid)
    mu = ds.empirical_log_mu(grid, w, data["train"], cfg["kde_bw"])
    rng = rng_for("e128-chain", float(cfg["force"]), seed, n)
    a = an.sample_grid_chain(lk, mu, grid, w, int(cfg["n_chain"]), int(cfg["chain_len"]), rng)
    Y = a + data["sigma"] * rng.standard_normal(a.shape)
    lo, hi = thresholds(cfg, data)
    c = ds.acf(Y, cfg["acf_lags"])
    return {**ds.dwell_row(Y, lo, hi), "var": float(Y.var()), "mean": float(Y.mean()),
            "acf": ";".join(f"{x:.6f}" for x in c)}


def _tag(rows, f):
    return [{"force": float(f), **r} for r in rows]


def _cell(args):
    cfg, f, kind, seed, n, arm = args
    c = cfg_at(cfg, f)
    t0 = time.time()
    if kind == "ref":
        return _tag([{**r, "kind": "ref"} for r in e98._ref_cell((c, seed))], f)
    if kind == "net":
        return _tag([{**r, "kind": "net"} for r in e98._net_cell((c, seed, n, arm))], f)
    rows = e98._kernel_cell((c, seed, n, arm))
    extra = {}
    if not rows[0].get("failed"):
        extra = chain_stats(c, e98.load(c), rows[0]["theta"], seed, n)
        extra["chain_wall"] = time.time() - t0 - float(rows[0].get("wall", 0.0))
    out = [{**r, "kind": "kernel", **extra} for r in rows]
    print(f"  [E128] F={f:.2f} s={seed} n={n} {arm} dsm={out[-1]['value']:.4f} "
          f"dwell lo/hi={extra.get('low_mean', np.nan):.1f}/{extra.get('high_mean', np.nan):.1f}", flush=True)
    return _tag(out, f)


def part_check(cfg, out, workers=1):
    rows = []
    for f in forces_of(cfg):
        c = cfg_at(cfg, f)
        data = e98.load(c)
        lo, hi = thresholds(c, data)
        a, b = ds.pooled_dwells(data["test"][None, :], lo, hi)
        ta, tb = ds.pooled_dwells(data["train"][None, :], lo, hi)
        row = dict(force=float(f), sha256=data["sha"], sha_ok=int(data["sha"] == e98.SHA256), column=data["column"],
                   n_points=data["n_points"], n_ok=int(data["n_points"] == int(c["n_points"])),
                   sigma=data["sigma"], sigma_ok=int(np.isfinite(data["sigma"])), clipped=data["clipped"],
                   pool=len(e98.train_pool(c, data)), lo=lo, hi=hi, **ds.summary(a, "test_low"),
                   **ds.summary(b, "test_high"), **ds.summary(ta, "train_low"), **ds.summary(tb, "train_high"),
                   test_var=float(data["test"].var()),
                   test_acf=";".join(f"{x:.6f}" for x in ds.acf(data["test"][None, :], c["acf_lags"])))
        for name, d in (("low", a), ("high", b)):
            row[f"test_{name}_band_lo"], row[f"test_{name}_band_hi"] = ds.bootstrap_mean_band(d, int(c["boot_draws"]))
        row["ok"] = int(row["sha_ok"] and row["n_ok"] and row["sigma_ok"])
        rows.append(row)
        print({k: row[k] for k in ("force", "ok", "sigma", "test_low_n", "test_low_mean", "test_high_n", "test_high_mean")},
              flush=True)
    write_csv(Path(out) / "check.csv", rows)


def part_cells(cfg, out, workers):
    cells = []
    for n in sorted(cfg["sizes"], reverse=True):
        for f in forces_of(cfg):
            for s in cfg["seeds"]:
                cells += [(cfg, f, "kernel", s, n, a) for a in cfg["arms"]]
    for n in sorted(cfg["sizes"], reverse=True):
        for f in forces_of(cfg):
            for s in cfg["seeds"]:
                cells += [(cfg, f, "net", s, n, a) for a in cfg["nets"]]
    cells += [(cfg, f, "ref", s, -1, "lmmse") for f in forces_of(cfg) for s in cfg["seeds"]]
    print(f"  cells: {len(cells)}", flush=True)
    write_csv(Path(out) / "e128.csv", run_cells(cells, _cell, workers, out, "e128.csv",
                                                key=lambda c: f"F{c[1]:.2f}_{c[2]}_s{c[3]}_n{c[4]}_{c[5]}"))


def main() -> None:
    parser = experiment_parser("e128_hairpin_forces", "One DNA hairpin at 16 forces")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"check": ("data check and test-block dwells", lambda c, o: part_check(c, o, w)),
             "cells": ("kernels, networks, lmmse and kernel chains", lambda c, o: part_cells(c, o, w))}
    if args.list_parts:
        print("\n".join(parts)); return
    selected = select_parts(parts, args.only)
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected) if args.only else "all"
    resolved = {"quick": args.quick, "parts": list(selected), "overrides": args.set, "forces_run": list(forces_of(cfg)),
                **cfg}
    write_json(out / f"params_{tag}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(cfg, out)


if __name__ == "__main__":
    main()
