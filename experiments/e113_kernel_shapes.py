#!/usr/bin/env python
"""E113 -- what the mixture and the MDN learn on the Laplace chain, kept this time so they can be drawn.

The user (12 Dec 2026), after Jerome's question on the Gibbs form: put the MDN in the kernel-families figure. E30 fitted
the mixture (C = 8, `em_bp`) and the MDN (C = 4, 1,516 parameters) by EM through exact grid BP on E03's Laplace bundles,
but kept only their risks; E56 kept the learned kernels of its six families on the same bundles. E113 refits E30's two
arms exactly as E30 did (E30's settings, E30's initialisation tags, E30's validation-selected checkpoint) and keeps,
per (seed, n, arm): the stationary-weighted Hellinger distance to the true kernel (E56's `kernel_hellinger`) and the
normalised learned law log K(. | a) at a in slice_a on the BP grid.

Parts
-----
fit        seeds x sizes x arms -> kernels.csv (one row per (seed, n, arm, t), E30's columns + kernel_hellinger) and
           kernels/<seed>_<n>_<arm>.npz (theta, grid, log K at slice_a)
densities  kernels/*.npz -> densities.csv in E56's format (what = log_K; a; x; value) for density_sizes
verify     THE GATE, post-fetch: sq_ref per (seed, n, t) equals E30's within relative 1e-12 (same bundles), and the
           refitted risks match E30's (reported, judged by the reader); exit 1 / 2 as E30's gate

PREDECLARED in experiments/registry/E113.json before this file was written.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402
from markov_score.kernels import MDNKernel, MixtureInnovationKernel  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.priors import LaplaceAR1  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402
from frozen_config import FROZEN  # noqa: E402

# Imported, not copied: E30's fit-and-select and settings, E03's bundles and estimand, E56's kernel error.
import e03_baselines as e03  # noqa: E402
import e30_joint_ladder as e30  # noqa: E402
from e56_kernel_families import _normalised, kernel_hellinger  # noqa: E402

T_SCHEDULE = e30.T_SCHEDULE
SQ_REF_RTOL = e30.SQ_REF_RTOL

SETTINGS = dict(e30.SETTINGS, density_sizes=(128, 512, 2048), slice_a=(-1.0, 0.0, 1.0))
QUICK = dict(e30.QUICK, arms=("em_bp", "mdn"), density_sizes=(32,))


def _key(cell):
    _, seed, n, arm = cell
    return f"{seed}_{n}_{arm}"


def _cell(args):
    cfg, seed, n, arm = args
    grid, weights = make_grid(cfg["half_width"], cfg["grid_size"])
    A, val, test, base = e03._cell_common(cfg, seed, n)
    groups = [(X, *alpha_delta(t)) for X, t in e03._one_view_groups(A, seed)]
    if arm == "em_bp":   # E30's initialisation, tag and checkpoint ladder, verbatim
        k0 = MixtureInnovationKernel.init(cfg["em_components"], rho=0.3, var=0.8, rng=rng_for("e30-em-init", seed, n))
        ck = cfg["em_checkpoints"]
    else:
        k0 = MDNKernel.init(cfg["mdn_components"], cfg["mdn_hidden"], rng_for("e30-mdn-init", seed, n))
        ck = cfg["mdn_checkpoints"]
    kern, pairs, info = e30._fit_and_select(cfg, k0, groups, grid, weights, val, test, ck)
    log_k = kern.log_transition_matrix(grid)
    kh = kernel_hellinger(log_k, LaplaceAR1(FROZEN.rho).log_transition_matrix(grid), grid, weights)
    lk = _normalised(log_k, weights)
    jj = [int(np.argmin(np.abs(grid - a))) for a in cfg["slice_a"]]
    kdir = ensure_dir(Path(cfg["_out"]) / "kernels")
    np.savez_compressed(kdir / f"{seed}_{n}_{arm}.npz", theta=np.asarray(kern.theta), grid=grid,
                        slice_a=grid[jj], log_k_slices=lk[:, jj].T)
    pooled = e03._risk(pairs)
    rows = [{**base, "arm": arm, "t": t, "sq_err": e, "sq_ref": r,
             "risk_level": float(np.sqrt(e / r)) if r > 0 else np.nan, "risk_pooled": pooled, **info,
             "kernel_hellinger": kh} for t, (e, r) in zip(T_SCHEDULE, pairs)]
    print(f"  [E113] seed={seed} n={n:>5} {arm:6s} pooled={pooled:.4f} hellinger={kh:.4f} "
          f"ck={info['checkpoint']} at_cap={info['at_cap']}", flush=True)
    return rows


def part_fit(cfg, out, workers):
    cfg = dict(cfg, _out=str(out))
    cells = [(cfg, s, n, a) for s in cfg["seeds"] for n in cfg["sizes"] for a in cfg["arms"]]
    rows = run_cells(cells, _cell, workers, out, "kernels.csv", key=_key)
    write_csv(Path(out) / "kernels.csv", rows)


def part_densities(cfg, out):
    rows = []
    for f in sorted((Path(out) / "kernels").glob("*.npz")):
        seed, n, arm = f.stem.split("_", 2)
        if int(n) not in cfg["density_sizes"]:
            continue
        z = np.load(f)
        for a, lk in zip(z["slice_a"], z["log_k_slices"]):
            rows += [{"seed": int(seed), "n_chains": int(n), "arm": arm, "what": "log_K", "a": float(a),
                      "x": float(x), "value": float(v)} for x, v in zip(z["grid"], lk)]
    write_csv(Path(out) / "densities.csv", rows)
    print(f"  [densities] {len(rows)} rows -> densities.csv", flush=True)


def part_verify(cfg, out):
    """THE GATE (post-fetch). Same bundles as E30: sq_ref per (seed, n, t) within 1e-12 relative of E30's, else
    exit 1; E30's outputs absent: exit 2. The risk match is written to verify.json and judged by read_e113 (G1)."""
    root = Path(__file__).resolve().parents[1]
    paths = sorted(root.glob("outputs/hpc_E30_s*/joint.csv"))
    if not paths:
        print("[verify] CANNOT VERIFY: outputs/hpc_E30_s*/joint.csv absent", flush=True)
        raise SystemExit(2)
    ref = pd.concat([pd.read_csv(p) for p in paths]).drop_duplicates(["seed", "n_chains", "arm", "t"])
    mine = pd.read_csv(Path(out) / "kernels.csv")
    keys = ["seed", "n_chains", "arm", "t"]
    j = mine.merge(ref[keys + ["sq_ref", "risk_pooled"]], on=keys, suffixes=("", "_e30"))
    if j.empty:
        print("[verify] CANNOT VERIFY: no overlapping (seed, n, arm, t) rows with E30", flush=True)
        raise SystemExit(2)
    d_ref = float(((j.sq_ref - j.sq_ref_e30).abs() / j.sq_ref_e30.abs()).max())
    d_risk = (j.risk_pooled - j.risk_pooled_e30).abs() / j.risk_pooled_e30.abs()
    write_json(Path(out) / "verify.json", {"rows": int(len(j)), "worst_rel_sq_ref_diff": d_ref, "rtol": SQ_REF_RTOL,
                                           "risk_rel_diff_max": float(d_risk.max()),
                                           "risk_rel_diff_median": float(d_risk.median())})
    print(f"[verify] {len(j)} rows; sq_ref max rel diff {d_ref:.3e}; risk rel diff median {d_risk.median():.3e}, "
          f"max {d_risk.max():.3e}", flush=True)
    if d_ref > SQ_REF_RTOL:
        print("[verify] FAIL -- not E30's bundles", flush=True)
        raise SystemExit(1)
    print("[verify] OK -- E30's bundles", flush=True)


def main() -> None:
    parser = experiment_parser("e113_kernel_shapes", "E30's mixture and MDN refitted with their learned kernels kept")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    parts = {"fit": ("refit em_bp and mdn as E30, keep the kernels", lambda c, o: part_fit(c, o, args.workers)),
             "densities": ("learned laws for the figure", part_densities),
             "verify": ("sq_ref identical to E30's", part_verify)}
    if args.list_parts:
        print("\n".join(parts))
        return
    selected = select_parts(parts, args.only)
    if "verify" in selected and not args.only:
        print("[verify] SKIPPED in a default run: a post-fetch gate (`--only verify`).", flush=True)
        selected = {k: v for k, v in selected.items() if k != "verify"}
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected) if args.only else "all"
    resolved = {"t_schedule": list(T_SCHEDULE), "quick": args.quick, "parts": list(selected),
                "overrides": args.set, **cfg}
    write_json(out / f"params_{tag}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(cfg, out)


if __name__ == "__main__":
    main()
