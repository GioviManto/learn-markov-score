#!/usr/bin/env python
"""E115 -- the MDN kernel with its number of components chosen on validation data (Laplace, hairpin, calcium).

The user (12 Dec 2026): the MDN's C = 4 was inherited from E25/E30 and never tuned; choose it on validation data, as
every other capacity choice, on synthetic and on real data. MDNKernel (an MLP 1 -> hidden -> hidden -> 3C reads the
previous value and outputs the weights, means and log-variances of C Gaussians) is fitted by EM through exact grid BP
for C in `components`; each pipeline chooses the checkpoint on validation, and the reader chooses C per (dataset, seed,
n) as the arm with the lowest validation loss.

Parts (one cluster job each, separate output directories)
-----
laplace   E03's bundles exactly as E30/E113 (e30._fit_and_select, E30's settings, init tag e30-mdn-init for every C, so
          C = 4 is E30's mdn cell) -> laplace.csv (E30's columns + components + kernel_hellinger) and
          kernels/<seed>_<n>_mdn<C>.npz (theta, grid, log K(.|a) at slice_a)
hairpin   E98's kernel cell unchanged with the MDN arms added to its kernel table -> hairpin.csv (E98's columns);
          plus free4 at the reproduction cell (seed, n) = repro
calcium   E96/E88's kernel cell unchanged with the MDN arms added -> calcium.csv (E88's columns), Spikefinder
          dataset `calcium_dataset`; plus free4 at the reproduction cell

PREDECLARED in experiments/registry/E115.json before this file was written.

    PYTHONPATH=src python experiments/e115_mdn_components.py --quick --output-dir outputs/E115_quick --workers 2
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from frozen_config import FROZEN  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402
from markov_score.kernels import MDNKernel  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.priors import LaplaceAR1  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

# Imported, not copied. e96 extends e88's kernel table with free4 at import; the MDN arms are added below, also at
# import, so every spawned worker (which re-imports this module) sees them.
import e03_baselines as e03  # noqa: E402
import e30_joint_ladder as e30  # noqa: E402
import e88_spikefinder as e88  # noqa: E402
import e96_spikefinder_arms as e96  # noqa: E402
import e98_hairpin as e98  # noqa: E402
from e56_kernel_families import _normalised, kernel_hellinger  # noqa: E402

SETTINGS = dict(
    components=(1, 2, 4, 8, 16), mdn_hidden=32,
    laplace_seeds=tuple(range(16)), laplace_sizes=(32, 128, 512, 2048), slice_a=(-1.0, 0.0, 1.0),
    hairpin_seeds=tuple(range(8)), hairpin_sizes=(256, 64, 16),
    calcium_dataset=7, calcium_seeds=(0, 1, 2, 3), calcium_sizes=(512, 128, 16),
    repro=(0, 16),
)
QUICK = dict(components=(1, 2), laplace_seeds=(0,), laplace_sizes=(32,), hairpin_seeds=(0,), hairpin_sizes=(32,),
             calcium_seeds=(0,), calcium_sizes=(32,), repro=(0, 32))


def mdn_arm(c: int) -> str:
    return f"mdn{int(c)}"


def components(arm: str) -> int | None:
    """C of an MDN arm name ('mdn8' -> 8), None for any other arm."""
    return int(arm[3:]) if arm.startswith("mdn") and arm[3:].isdigit() else None


# ------------------------------------------------------------------------------------- kernel tables (patched)

_e98_kernel0 = e98._kernel0
_e88_kernel0, _e88_ladder = e88._kernel0, e88._ladder          # already e96's (free4 added)


def _hairpin_kernel0(cfg, arm, seed, n):
    c = components(arm)
    if c is None:
        return _e98_kernel0(cfg, arm, seed, n)
    return MDNKernel.init(c, int(cfg["mdn_hidden"]), rng_for("e115-mdn-init", "hairpin", c, seed, n))


def _calcium_kernel0(cfg, arm, k, seed, n):
    c = components(arm)
    if c is None:
        return _e88_kernel0(cfg, arm, k, seed, n)
    return MDNKernel.init(c, int(cfg["mdn_hidden"]), rng_for("e115-mdn-init", "calcium", k, c, seed, n))


def _calcium_ladder(cfg, arm):
    if components(arm) is not None:
        return tuple(int(x) for x in cfg["free_ladder"])
    return _e88_ladder(cfg, arm)


e98._kernel0 = _hairpin_kernel0                                 # e98's cell uses free_ladder for every non-energy arm
e88._kernel0, e88._ladder = _calcium_kernel0, _calcium_ladder


# ------------------------------------------------------------------------------------------------- cells

def _laplace_cell(args):
    cfg, seed, n, c = args
    grid, weights = make_grid(cfg["half_width"], cfg["grid_size"])
    A, val, test, base = e03._cell_common(cfg, seed, n)
    groups = [(X, *alpha_delta(t)) for X, t in e03._one_view_groups(A, seed)]
    k0 = MDNKernel.init(int(c), int(cfg["mdn_hidden"]), rng_for("e30-mdn-init", seed, n))   # E30's tag: C 4 = E30
    kern, pairs, info = e30._fit_and_select(cfg, k0, groups, grid, weights, val, test, cfg["mdn_checkpoints"])
    log_k = kern.log_transition_matrix(grid)
    kh = kernel_hellinger(log_k, LaplaceAR1(FROZEN.rho).log_transition_matrix(grid), grid, weights)
    lk = _normalised(log_k, weights)
    jj = [int(np.argmin(np.abs(grid - a))) for a in cfg["slice_a"]]
    arm = mdn_arm(c)
    np.savez_compressed(ensure_dir(Path(cfg["_out"]) / "kernels") / f"{seed}_{n}_{arm}.npz",
                        theta=np.asarray(kern.theta), grid=grid, slice_a=grid[jj], log_k_slices=lk[:, jj].T)
    pooled = e03._risk(pairs)
    rows = [{**base, "arm": arm, "components": int(c), "t": t, "sq_err": e, "sq_ref": r,
             "risk_level": float(np.sqrt(e / r)) if r > 0 else np.nan, "risk_pooled": pooled, **info,
             "kernel_hellinger": kh} for t, (e, r) in zip(e30.T_SCHEDULE, pairs)]
    print(f"  [E115] laplace seed={seed} n={n:>5} C={c:>2} pooled={pooled:.4f} val={info['val_risk']:.4f} "
          f"hellinger={kh:.4f} ck={info['checkpoint']} at_cap={info['at_cap']}", flush=True)
    return rows


def _hairpin_cell(args):
    """E98's kernel cell, unchanged; the arm table above supplies the MDN arms."""
    rows = e98._kernel_cell(args)
    arm = args[3]
    for r in rows:
        r["components"] = components(arm) or -1
    v = [r["value"] for r in rows if r.get("metric") == "dsm" and r.get("level") == -1]
    print(f"  [E115] hairpin seed={args[1]} n={args[2]:>4} {arm:6s} test_dsm={v[0] if v else float('nan'):.4f}",
          flush=True)
    return rows


def _calcium_cell(args):
    """E88's kernel cell (with E96's arm table), unchanged; the arm table above supplies the MDN arms."""
    rows = e88._kernel_cell(args)
    arm = args[4]
    for r in rows:
        r["components"] = components(arm) or -1
    v = [r["value"] for r in rows if r.get("metric") == "dsm" and r.get("level") == -1 and r.get("neuron", -1) == -1]
    print(f"  [E115] calcium k={args[1]} seed={args[2]} n={args[3]:>4} {arm:6s} "
          f"test_dsm={v[0] if v else float('nan'):.4f}", flush=True)
    return rows


# ------------------------------------------------------------------------------------------------- parts

def _arms(cfg):
    return [mdn_arm(c) for c in sorted(cfg["components"], reverse=True)]      # largest C first: the pool's tail


def part_laplace(cfg, out, workers):
    c30 = {**e30.SETTINGS, **(e30.QUICK if cfg["_quick"] else {}), "mdn_hidden": int(cfg["mdn_hidden"]),
           "slice_a": cfg["slice_a"], "_out": str(out)}
    cells = [(c30, s, n, c) for n in sorted(cfg["laplace_sizes"], reverse=True) for c in sorted(cfg["components"],
             reverse=True) for s in cfg["laplace_seeds"]]
    rows = run_cells(cells, _laplace_cell, workers, out, "laplace.csv", key=lambda x: f"{x[1]}_{x[2]}_mdn{x[3]}")
    write_csv(Path(out) / "laplace.csv", rows)


def part_hairpin(cfg, out, workers):
    c98 = {**e98.SETTINGS, **(e98.QUICK if cfg["_quick"] else {}), "mdn_hidden": int(cfg["mdn_hidden"])}
    cells = [(c98, s, n, a) for n in sorted(cfg["hairpin_sizes"], reverse=True) for a in _arms(cfg)
             for s in cfg["hairpin_seeds"]]
    cells.append((c98, int(cfg["repro"][0]), int(cfg["repro"][1]), "free4"))
    rows = run_cells(cells, _hairpin_cell, workers, out, "hairpin.csv", key=lambda x: f"{x[1]}_{x[2]}_{x[3]}")
    write_csv(Path(out) / "hairpin.csv", rows)


def part_calcium(cfg, out, workers):
    k = int(cfg["calcium_dataset"])
    c96 = {**e96.SETTINGS, **(e96.QUICK if cfg["_quick"] else {}), "datasets": (k,), "mdn_hidden": int(cfg["mdn_hidden"])}
    cells = [(c96, k, s, n, a) for n in sorted(cfg["calcium_sizes"], reverse=True) for a in _arms(cfg)
             for s in cfg["calcium_seeds"]]
    cells.append((c96, k, int(cfg["repro"][0]), int(cfg["repro"][1]), "free4"))
    rows = run_cells(cells, _calcium_cell, workers, out, "calcium.csv",
                     key=lambda x: f"{x[1]}_{x[2]}_{x[3]}_{x[4]}")
    write_csv(Path(out) / "calcium.csv", rows)


def main() -> None:
    parser = experiment_parser("e115_mdn_components", "the MDN kernel with C chosen on validation data")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    cfg["_quick"] = bool(args.quick)
    parts = {"laplace": ("MDN for every C on E03's Laplace bundles", lambda c, o: part_laplace(c, o, args.workers)),
             "hairpin": ("MDN for every C in E98's hairpin pipeline", lambda c, o: part_hairpin(c, o, args.workers)),
             "calcium": ("MDN for every C in E96's calcium pipeline", lambda c, o: part_calcium(c, o, args.workers))}
    if args.list_parts:
        print("\n".join(parts))
        return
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
