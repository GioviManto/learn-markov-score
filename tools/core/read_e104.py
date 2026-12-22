#!/usr/bin/env python
"""E104 — the predeclared read (experiments/registry/E104.json): gates G1-G3, P1-P4, D1-D3.

The calcium noise-level estimators: E0 (E88's lags 0-2), E1 (two exponentials on lags 1-6), E2 (Welch floor, descriptive
only) on E99's synthetic rungs with known noise, on the ten real Spikefinder datasets, and inside E88's energy refit.

Written on 22 Dec 2026 BEFORE any E104 output existed (the job had not been submitted).

Inputs (frozen): outputs/hpc_E104/e104.csv; outputs/hpc_E88_check2/check.csv (G1);
outputs/hpc_E88_kern_a2/kernels.csv and outputs/hpc_E88_kern_b2/kernels.csv (G3).

Conventions fixed here, before the data (amendment of 22 Dec 2026):
  * A synthetic cell is (rung, sigma, seed, estimator); its value is the median over traces (computed by the driver).
    Relative error = |value - sigma| / sigma. P1 uses the median over seeds 0-3 of the cell values (all four needed).
  * A real dataset's value is the median over its neurons of the clipped estimate (column value_clipped).
  * The refit DSM of a (dataset, estimator) is the 'dsm' row at level -1 (mean over the twelve levels).
  * A missing or FAILED cell counts AGAINST the prediction it enters.
  * Exit status 1 if a gate fails or an input is missing; predictions print verdicts and do not set the exit status.

    PYTHONPATH=src python tools/core/read_e104.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _jgb_review import ROOT, verdict  # noqa: E402

RUNGS = ("R0", "R1", "R2", "R3", "R4", "R5")
SIGMAS = (0.05, 0.15, 0.3, 0.5)
SEEDS = (0, 1, 2, 3)
ESTIMATORS = ("E0", "E1", "E2")
DATASETS = tuple(range(1, 11))
CLIP_LO = 0.05
G1_TOL, G3_TOL, TOL15 = 1e-6, 0.01, 0.15


class Data:
    def __init__(self, outputs: Path):
        self.o = outputs
        need = [outputs / "hpc_E104" / "e104.csv", outputs / "hpc_E88_check2" / "check.csv",
                outputs / "hpc_E88_kern_a2" / "kernels.csv", outputs / "hpc_E88_kern_b2" / "kernels.csv"]
        miss = [p for p in need if not p.exists()]
        if miss:
            print("missing input: " + ", ".join(map(str, miss)))
            sys.exit(1)
        d = pd.read_csv(need[0], low_memory=False)
        if "failed" not in d:
            d["failed"] = 0
        d["failed"] = d["failed"].fillna(0).astype(int)
        self.d = d
        self.check = pd.read_csv(need[1])
        self.e88 = pd.concat([pd.read_csv(need[2], low_memory=False), pd.read_csv(need[3], low_memory=False)])

    def syn(self, rung, sd, seed, est):
        d = self.d
        r = d[(d.part == "syn") & (d.rung == rung) & np.isclose(d.sigma, sd) & (d.seed == seed) & (d.estimator == est)]
        return r.iloc[0] if len(r) == 1 else None

    def syn_ok(self, rung, sd, seed, est) -> float:
        """the cell's value if it exists, is not FAILED and is finite; else NaN."""
        r = self.syn(rung, sd, seed, est)
        if r is None or int(r["failed"]) or not np.isfinite(float(r["value"])):
            return np.nan
        return float(r["value"])

    def real_value(self, k, est) -> float:
        d = self.d
        r = d[(d.part == "real") & (d.dataset == k) & (d.estimator == est) & (d.failed == 0)]
        return float(np.median(r.value_clipped.astype(float))) if len(r) else np.nan

    def refit_dsm(self, k, est) -> float:
        d = self.d
        r = d[(d.part == "refit") & (d.dataset == k) & (d.estimator == est) & (d.metric == "dsm") & (d.level == -1)
              & (d.failed == 0)]
        return float(r.value.iloc[0]) if len(r) == 1 else np.nan

    def e88_dsm(self, k) -> float:
        e = self.e88
        r = e[(e.dataset == k) & (e.arm == "energy") & (e.n_req == 256) & (e.seed == 0) & (e.metric == "dsm")
              & (e.level == -1)]
        return float(r.value.iloc[0]) if len(r) == 1 else np.nan


def rel(v, sd) -> float:
    return abs(v - sd) / sd if np.isfinite(v) else np.nan


def seed_median(vals) -> float:
    v = np.asarray(vals, float)
    return float(np.median(v)) if len(v) and np.all(np.isfinite(v)) else np.nan


# ============================================================================================ gates

def gate_g1(D: Data):
    d = D.d
    r = d[(d.part == "g1") & (d.estimator == "E0")]
    c = D.check[D.check.gate == "G2"]
    if len(r) != 1 or len(c) != 1:
        return False, "g1 row or E88's G2 row missing"
    diff = abs(float(r.value.iloc[0]) - float(c.sigma_med.iloc[0]))
    return diff <= G1_TOL, f"E0 {float(r.value.iloc[0]):.7f} vs E88 {float(c.sigma_med.iloc[0]):.7f}, |diff| {diff:.1e}"


def gate_g2(D: Data):
    missing, bad, failing = 0, 0, {e: 0 for e in ESTIMATORS}
    for rung in RUNGS:
        for sd in SIGMAS:
            for s in SEEDS:
                for e in ESTIMATORS:
                    r = D.syn(rung, sd, s, e)
                    if r is None:
                        missing += 1
                    elif int(r["failed"]):
                        failing[e] += 1
                    elif not np.isfinite(float(r["value"])):
                        bad += 1
    ok = missing == 0 and bad == 0
    return ok, (f"{len(RUNGS) * len(SIGMAS) * len(SEEDS) * len(ESTIMATORS)} cells: missing {missing}, non-finite unrecorded "
                f"{bad}, recorded failing " + ", ".join(f"{e} {n}" for e, n in failing.items()))


def gate_g3(D: Data):
    parts, ok = [], True
    for k in DATASETS:
        a, b = D.refit_dsm(k, "E0"), D.e88_dsm(k)
        r = abs(a - b) / abs(b) if np.isfinite(a) and np.isfinite(b) and b != 0 else np.nan
        ok &= bool(np.isfinite(r) and r <= G3_TOL)
        parts.append(f"{k}:{r:.1e}" if np.isfinite(r) else f"{k}:missing")
    return ok, "relative |E0 - E88| per dataset " + " ".join(parts)


def coverage(D: Data):
    d = D.d
    n_real = d[(d.part == "real") & (d.failed == 0)].groupby(["dataset", "estimator"]).size()
    n_ref = sum(np.isfinite(D.refit_dsm(k, e)) for k in DATASETS for e in ESTIMATORS)
    fails = int(d[d.part == "refit"].failed.sum())
    print(f"coverage: real (dataset, estimator) pairs {len(n_real)}/{len(DATASETS) * len(ESTIMATORS)}; refit cells with a "
          f"test DSM {n_ref}/{len(DATASETS) * len(ESTIMATORS)}; FAILED refit rows {fails}")


# ============================================================================================ predictions

def p1(D: Data):
    parts, ok = [], True
    for rung in ("R0", "R1"):
        for sd in SIGMAS:
            m = seed_median([D.syn_ok(rung, sd, s, "E0") for s in SEEDS])
            e = rel(m, sd)
            ok &= bool(np.isfinite(e) and e <= TOL15)
            parts.append(f"{rung} {sd:g}: {e:.3f}" if np.isfinite(e) else f"{rung} {sd:g}: missing")
    return verdict("P1", ok, "E0 seed-median relative error (<= 0.15 at all eight) | " + "; ".join(parts))


def p2(D: Data):
    parts, ok = [], True
    for rung in ("R2", "R3", "R5"):
        for sd in (0.05, 0.15):
            off0 = sum(bool(np.isfinite(e) and e > TOL15) for e in (rel(D.syn_ok(rung, sd, s, "E0"), sd) for s in SEEDS))
            in1 = sum(bool(np.isfinite(e) and e <= TOL15) for e in (rel(D.syn_ok(rung, sd, s, "E1"), sd) for s in SEEDS))
            ok &= off0 >= 3 and in1 >= 3
            parts.append(f"{rung} {sd:g}: E0 off {off0}/4, E1 within {in1}/4")
    return verdict("P2", ok, "; ".join(parts))


def p3(D: Data):
    v1 = {k: D.real_value(k, "E1") for k in DATASETS}
    v0 = {k: D.real_value(k, "E0") for k in DATASETS}
    n1 = sum(bool(np.isfinite(v) and v > CLIP_LO) for v in v1.values())
    n0 = sum(bool(np.isfinite(v) and v > CLIP_LO) for v in v0.values())
    return verdict("P3", n1 >= 7, f"datasets above the 0.05 clip: E1 {n1}/10 (need 7), E0 {n0}/10 | E1 per dataset "
                   + " ".join(f"{k}:{v:.3f}" for k, v in v1.items()))


def refit_change(D: Data, k, est="E1") -> float:
    a, b = D.refit_dsm(k, est), D.refit_dsm(k, "E0")
    return abs(a - b) / b if np.isfinite(a) and np.isfinite(b) and b != 0 else np.nan


def p4(D: Data):
    ch = {k: refit_change(D, k) for k in DATASETS}
    big = sum(bool(np.isfinite(c) and c > 0.03) for c in ch.values())
    small = all(bool(np.isfinite(ch[k]) and ch[k] < 0.01) for k in (6, 7, 8, 10))
    return verdict("P4", big >= 3 and small, f"|DSM(E1) - DSM(E0)| / DSM(E0): > 3% in {big}/10 (need 3); "
                   f"< 1% in 6, 7, 8, 10: {'yes' if small else 'no'} | " + " ".join(f"{k}:{c:.4f}" for k, c in ch.items()))


# ============================================================================================ descriptive

def d1(D: Data):
    print("\nD1 sigma per estimator per dataset (median over neurons, clipped) and t0 = log(1 + sigma^2) / 2:")
    for k in DATASETS:
        vals = {e: D.real_value(k, e) for e in ESTIMATORS}
        print(f"  dataset {k:2d}: " + "  ".join(f"{e} {v:.3f} (t0 {np.log1p(v * v) / 2:.4f})" for e, v in vals.items()))


def d2(D: Data):
    print("\nD2 relative error, seed median, per rung and noise level (E0 / E1 / E2):")
    for rung in RUNGS:
        cells = []
        for sd in SIGMAS:
            e = [rel(seed_median([D.syn_ok(rung, sd, s, est) for s in SEEDS]), sd) for est in ESTIMATORS]
            cells.append(f"{sd:g}: " + "/".join(f"{x:.2f}" for x in e))
        print(f"  {rung}: " + "  ".join(cells))


def d3(D: Data):
    moved = [k for k in DATASETS if D.real_value(k, "E0") <= CLIP_LO < D.real_value(k, "E1")]
    print(f"\nD3 datasets at E0's clip that E1 moves above it: {len(moved)} {moved}")
    e2 = {k: refit_change(D, k, "E2") for k in DATASETS}
    print("    refit change with E2 (descriptive): " + " ".join(f"{k}:{c:.4f}" for k, c in e2.items()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    D = Data(Path(ap.parse_args(argv).outputs))
    checks = [("G1 E0 = E88's G2 check", gate_g1(D)), ("G2 synthetic cells finite or recorded failing", gate_g2(D)),
              ("G3 E0 refit = E88's energy row", gate_g3(D))]
    for name, (ok, msg) in checks:
        print(f"{name}: {msg} -> {'PASS' if ok else 'FAIL'}")
    coverage(D)
    print()
    p1(D)
    p2(D)
    p3(D)
    p4(D)
    d1(D)
    d2(D)
    d3(D)
    ok = all(c[1][0] for c in checks)
    print(f"\n(gates {'passed' if ok else 'FAILED: verdicts are provisional'})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
