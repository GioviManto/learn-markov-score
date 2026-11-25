#!/usr/bin/env python
"""Read E97 (the pair-state kernel on real calcium imaging) against experiments/registry/E97.json.

    python tools/core/read_e97.py

Inputs: outputs/hpc_E97_kern_* (kernels.csv); E96's outputs for P2-P4 (read_e96.py's loader and conventions). Written on
25 Nov 2026 BEFORE any E97 output existed (only quick smoke runs and one timing cell, whose loss was not printed).
Conventions fixed here:
  * a fit's test DSM loss is its level = -1 row; n = n_req; seed means over seeds 0-3; a FAILED or missing cell makes that
    seed mean NaN, and a comparison with a NaN side counts AGAINST the prediction;
  * G1 is checked at deployment (pytest on the deployed revision, recorded in the registry), not here;
  * G2: every grid_check value of the seed-0, n = 512 cells of the pair arm (one per dataset) <= 1e-2; a missing one fails;
  * G3: every (dataset, seed, n, arm) cell present and not FAILED (reported; missing cells count against through NaN);
  * P1: at n = 512 pair below pair0 in >= 8/10 datasets; P2: at n = 512 pair below E96's energy in >= 7/10;
    P3: at n = 512 pair below E96's bigru in >= 5/10; P4: at n = 32 pair below each of E96's mlp, window, transformer,
    bigru in >= 7/10. P2-P4 are read only if E96's G1 passed (read_e96.gate1).
Descriptive: D1 pair, pair0 and E96's arms per dataset and n; D2 phi2 per dataset at n = 512 (seed median) and the second
root of z^2 - phi1 z - phi2; D3 the number of datasets in which each arm is lowest, per n.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import read_e96 as r96
from _jgb_review import ROOT, verdict

DATASETS, SEEDS, SIZES = r96.DATASETS, r96.SEEDS, r96.SIZES
ARMS = ("pair", "pair0")


def load():
    parts = sorted((ROOT / "outputs").glob("hpc_E97_kern_*/kernels.csv"))
    d = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    d["failed"] = d["failed"].fillna(0).astype(int)
    return d


def table(d):
    x = d[(d.metric == "dsm") & (d.level == -1) & (d.failed == 0)]
    return x.drop_duplicates(["dataset", "seed", "n_req", "arm"], keep="last").set_index(["dataset", "seed", "n_req", "arm"])


def main() -> int:
    d = load()
    t = table(d)
    print("E97 gates")
    chk = [float(t.grid_check.get((ds, 0, 512, "pair"), np.nan)) for ds in DATASETS]
    ok2 = all(np.isfinite(c) and c <= 1e-2 for c in chk)
    print(f"  G2 grid 141 vs 201 points (seed 0, n = 512, pair): " + ", ".join(f"{c:.1e}" for c in chk)
          + f" -> {'ok' if ok2 else 'FAIL'}")
    want = [(ds, s, nn, a) for ds in DATASETS for s in SEEDS for nn in SIZES for a in ARMS]
    missing = [c for c in want if c not in t.index]
    print(f"  G3 coverage: {len(want) - len(missing)}/{len(want)} cells, {int((d.metric == 'failed').sum())} FAILED; "
          f"missing (first 5) {missing[:5]} -> {'ok' if not missing else 'INCOMPLETE (counts against)'}")

    k96, n96, ref96 = r96.load()
    t96 = r96.table(k96, n96)
    print("E96 gate (for P2-P4)")
    ok96 = r96.gate1(t96)
    both = pd.concat([t96[["value"]], t[["value"]]])

    def sm(ds, n, arm):
        v = [both.value.get((ds, s, n, arm), np.nan) for s in SEEDS]
        return float(np.mean(v)) if np.all(np.isfinite(v)) else float("nan")

    below = r96.below
    print("E97 predictions")
    p1 = [ds for ds in DATASETS if below(sm(ds, 512, "pair"), sm(ds, 512, "pair0"))]
    verdict("P1", len(p1) >= 8, f"pair below pair0 at n = 512 in {len(p1)}/10 datasets {p1}")
    if ok96:
        p2 = [ds for ds in DATASETS if below(sm(ds, 512, "pair"), sm(ds, 512, "energy"))]
        verdict("P2", len(p2) >= 7, f"pair below E96 energy at n = 512 in {len(p2)}/10 datasets {p2}")
        p3 = [ds for ds in DATASETS if below(sm(ds, 512, "pair"), sm(ds, 512, "bigru"))]
        verdict("P3", len(p3) >= 5, f"pair below E96 bigru at n = 512 in {len(p3)}/10 datasets {p3}")
        p4 = [ds for ds in DATASETS if all(below(sm(ds, 32, "pair"), sm(ds, 32, a)) for a in r96.NETS)]
        verdict("P4", len(p4) >= 7, f"pair below every E96 network at n = 32 in {len(p4)}/10 datasets {p4}")
    else:
        print("  P2-P4 not read: E96's G1 failed")
    print(f"\n(gates {'passed' if ok2 else 'NOT passed'}: verdicts stand only if G2 passed)")

    allarms = r96.ARMS + ARMS
    print("\nD1 test DSM loss, seed means")
    with pd.option_context("display.width", 250, "display.max_columns", 80):
        for nn in SIZES:
            tab = pd.DataFrame({a: [sm(ds, nn, a) for ds in DATASETS] for a in allarms}, index=pd.Index(DATASETS, name="dataset"))
            print(f"n = {nn}\n" + tab.to_string(float_format=lambda v: f"{v:.4f}"))
            best = tab.dropna(how="all").idxmin(axis=1)
            print("  lowest: " + ", ".join(f"{a} {int((best == a).sum())}" for a in allarms))
    ph = d[(d.metric == "dsm") & (d.level == -1) & (d.arm == "pair") & (d.n_req == 512) & (d.failed == 0)]
    ph = ph.drop_duplicates(["dataset", "seed"]).groupby("dataset")[["phi1", "phi2"]].median()
    ph["root2"] = [float(np.sort(np.abs(np.roots([1.0, -p1, -p2])))[0]) for p1, p2 in zip(ph.phi1, ph.phi2)]
    print("\nD2 pair kernel at n = 512 (seed medians): phi1, phi2, the smaller |root| of z^2 - phi1 z - phi2")
    print(ph.to_string(float_format=lambda v: f"{v:.3f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
