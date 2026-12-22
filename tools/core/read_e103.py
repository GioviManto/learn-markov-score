#!/usr/bin/env python
"""E103 -- the predeclared read (experiments/registry/E103.json, amendment of 22 Dec 2026): G1-G3, P1-P4, D1-D4.

A vector state per site (d = 1-4 coordinates, coupling lam in 0, 0.2, 0.5, seeds 0-3): the product kernel with the true
marginals (prod_true) and learned (prod), the learned factorised kernel (tree), and particle smoothing with the true kernel
(particle, M in 256, 1024, 4096), each against the exact joint-state reference.

Written on 22 Dec 2026 BEFORE any E103 output existed (the job had not been submitted).

Inputs (frozen): outputs/hpc_E103/{ref.csv, arms.csv}; outputs/hpc_E103/pmeans/*.npz (d = 4 self-consistency only).

Conventions fixed here, before the data:
  * One row per fit or cell (the per-level rows collapsed; the pooled risk). A FAILED row is NaN.
  * "Seed medians": the median over seeds 0-3, NaN unless all four seeds are finite, so a missing or FAILED cell makes the
    prediction fail.
  * d = 1 is run at lam = 0 only. One coordinate has no coupling, so that chain is also the lam = 0.5 chain, and P4's
    lam = 0.5 timing series takes the d = 1 point from it.
  * P1's slope is log(med(0.5) / med(0.2)) / log(0.5 / 0.2). P4's slope is the least-squares slope of log(wall time per
    site) on log(d), with the seed medians at M = 4096.
  * Exit status 1 if G1 or G2 fails or an input is missing. G3 and the predictions print verdicts and do not set the
    exit status.

    PYTHONPATH=src python tools/core/read_e103.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _jgb_review import ROOT, one_per_fit, verdict  # noqa: E402

SEEDS = (0, 1, 2, 3)
LAMS = (0.0, 0.2, 0.5)
DIMS, PF_DIMS = (1, 2, 3), (1, 2, 3, 4)
SIZES = (256, 2048)
MS = (256, 1024, 4096)
G1_TOL = {2: 1e-2, 3: 2e-2}
G2_TOL = 2e-2
P1_EXACT = 1e-2
KEYS = ["part", "arm", "d", "lam", "seed", "n_chains", "M"]


def lams(d):
    return (0.0,) if d == 1 else LAMS


def expected():
    """(arm, d, lam, n or None, M or None) of every registered cell, per seed."""
    out = [("prod_true", d, lam, None, None) for d in DIMS for lam in lams(d)]
    out += [("prod", d, lam, n, None) for d in DIMS for lam in lams(d) for n in SIZES]
    out += [("tree", d, lam, n, None) for d in DIMS if d >= 2 for lam in lams(d) for n in SIZES]
    out += [("particle", d, lam, None, M) for d in PF_DIMS for lam in lams(d) for M in MS]
    return out


class Data:
    def __init__(self, outputs: Path):
        o = outputs / "hpc_E103"
        miss = [str(p) for p in (o / "ref.csv", o / "arms.csv") if not p.exists()]
        if miss:
            print("missing input: " + ", ".join(miss))
            sys.exit(1)
        d = pd.concat([pd.read_csv(o / "ref.csv", low_memory=False), pd.read_csv(o / "arms.csv", low_memory=False)],
                      ignore_index=True, sort=False)
        for c in ("n_chains", "M"):
            if c not in d:
                d[c] = np.nan
        d["lam"] = d.lam.astype(float).round(1)
        self.all = one_per_fit(d, [k for k in KEYS if k in d])
        self.o = o

    def rows(self, arm, d, lam, n=None, M=None):
        r = self.all[(self.all.arm == arm) & (self.all.d == d) & np.isclose(self.all.lam, lam)]
        if n is not None:
            r = r[r.n_chains == n]
        if M is not None:
            r = r[r.M == M]
        return r

    def vals(self, arm, d, lam, n=None, M=None, col="risk"):
        s = self.rows(arm, d, lam, n, M).set_index("seed")[col]
        return np.array([s.get(i, np.nan) for i in SEEDS], dtype=float)

    def med(self, *a, **k):
        v = self.vals(*a, **k)
        return float(np.median(v)) if np.all(np.isfinite(v)) else float("nan")

    def gate(self, part, d):
        r = self.all[(self.all.part == part) & (self.all.d == d)]
        return float(r.risk.iloc[0]) if len(r) == 1 else float("nan")


def gates(D: Data):
    ok = True
    for d, tol in G1_TOL.items():
        v = D.gate("g1", d)
        good = bool(np.isfinite(v) and v < tol)
        ok &= good
        print(f"G1 d={d}: reference vs finer and wider grid, pooled relative difference {v:.2e} (< {tol:.0e}) -> "
              f"{'PASS' if good else 'FAIL'}")
    v = D.gate("g2", 1)
    good = bool(np.isfinite(v) and v < G2_TOL)
    ok &= good
    print(f"G2: 16384 particles at d=1 vs the reference, {v:.2e} (< {G2_TOL:.0e}) -> {'PASS' if good else 'FAIL'}")
    return ok


def coverage(D: Data):
    total = bad = 0
    for arm, d, lam, n, M in expected():
        r = D.vals(arm, d, lam, n, M) if not (arm == "particle" and d == 4) else None
        if r is None:                                        # d = 4 has no reference: present and not failed
            rr = D.rows(arm, d, lam, None, M).set_index("seed")
            ok = np.array([i in rr.index and int(rr.failed.get(i, 1) or 0) == 0 for i in SEEDS])
        else:
            ok = np.isfinite(r)
        total += len(SEEDS)
        bad += int((~ok).sum())
    good = bad == 0
    print(f"G3 coverage: {total - bad}/{total} registered cells present and finite -> {'PASS' if good else 'FAIL'}")
    same = tot = 0
    for d in DIMS:
        for lam in lams(d):
            for s in SEEDS:
                r = D.all[(D.all.d == d) & np.isclose(D.all.lam, lam) & (D.all.seed == s) & (D.all.part != "g1")]
                if len(r) and "test_bundle" in r:
                    tot += 1
                    same += int(r.test_bundle.nunique() == 1)
    print(f"consistency: every arm on one test bundle in {same}/{tot} (d, lam, seed)")
    return good


def p1(D: Data):
    parts, ok = [], True
    for d in DIMS:
        m = D.med("prod_true", d, 0.0)
        ok &= bool(np.isfinite(m) and m < P1_EXACT)
        parts.append(f"lam=0 d={d} {m:.2e}")
    for d in (2, 3):
        a, b = D.med("prod_true", d, 0.2), D.med("prod_true", d, 0.5)
        slope = float(np.log(b / a) / np.log(0.5 / 0.2)) if a > 0 and b > 0 else float("nan")
        ok &= bool(np.isfinite(slope) and 1.0 <= slope <= 3.0)
        parts.append(f"d={d} slope {slope:.2f} ({a:.3e} -> {b:.3e})")
    return verdict("P1", ok, "prod_true < 1e-2 at lam=0; slope in [1, 3] | " + "; ".join(parts))


def p2(D: Data):
    t, p = D.med("tree", 3, 0.5, n=2048), D.med("prod", 3, 0.5, n=2048)
    ok = bool(np.isfinite(t) and np.isfinite(p) and t <= p / 3)
    return verdict("P2", ok, f"d=3 lam=0.5 n=2048: tree {t:.4f} vs prod {p:.4f} (ratio {t / p:.3f}, needs <= 1/3)")


def p3(D: Data):
    pf, pf1, tr = D.med("particle", 3, 0.5, M=4096), D.med("particle", 3, 0.5, M=1024), D.med("tree", 3, 0.5, n=2048)
    a = bool(np.isfinite(pf) and np.isfinite(tr) and pf <= 3 * tr)
    b = bool(np.isfinite(pf1) and np.isfinite(pf) and pf1 / pf <= 2)
    return verdict("P3", a and b, f"d=3 lam=0.5: particle(4096) {pf:.4f} vs 3 x tree(2048) {3 * tr:.4f}; "
                                  f"particle(1024)/particle(4096) {pf1 / pf:.3f} (<= 2)")


def p4(D: Data):
    print(f"  P4 (i): reported, not tested: a dense d=4 kernel on 31 points has 31^8 = {31 ** 8:.2e} entries")
    w = [D.med("particle", d, 0.0 if d == 1 else 0.5, M=4096, col="wall_per_site") for d in PF_DIMS]
    if not np.all(np.isfinite(w)):
        return verdict("P4", False, "particle wall time per site at M=4096 missing for some d")
    slope = float(np.polyfit(np.log(PF_DIMS), np.log(w), 1)[0])
    return verdict("P4", slope <= 1.2, f"(ii) particle wall/site at M=4096 lam=0.5 against d=1..4: "
                                       + " ".join(f"{x:.2e}" for x in w) + f" s; log-log slope {slope:.2f} (<= 1.2)")


def descriptive(D: Data):
    print("\nD1 seed-median pooled relative score error against the reference (d <= 3):")
    for lam in LAMS:
        for d in DIMS:
            if lam not in lams(d):
                continue
            row = [f"prod_true {D.med('prod_true', d, lam):.4f}"]
            row += [f"prod n={n} {D.med('prod', d, lam, n=n):.4f}" for n in SIZES]
            if d >= 2:
                row += [f"tree n={n} {D.med('tree', d, lam, n=n):.4f}" for n in SIZES]
            row += [f"pf M={M} {D.med('particle', d, lam, M=M):.4f}" for M in MS]
            print(f"  lam={lam} d={d}: " + "  ".join(row))
    print("\nD2/D4 seed-median wall time per site and chain (s):")
    for d in PF_DIMS:
        lam = 0.0 if d == 1 else 0.5
        parts = []
        if d in DIMS:
            r = D.rows("ref", d, lam)
            if len(r) and "wall_per_site" in r:
                parts.append(f"ref {r.wall_per_site.median():.2e} (ops {int(r.ops_per_site.iloc[0]):.2e})")
            parts.append(f"prod_true {D.med('prod_true', d, lam, col='wall_per_site'):.2e}")
            if d >= 2:
                parts.append(f"tree(2048) {D.med('tree', d, lam, n=2048, col='wall_per_site'):.2e}")
        parts += [f"pf M={M} {D.med('particle', d, lam, M=M, col='wall_per_site'):.2e}" for M in MS]
        print(f"  d={d} lam={lam}: " + "  ".join(parts))
    print("\nD3 particle error against M (seed medians): see D1's pf columns.")
    pm = D.o / "pmeans"
    print("\nd=4 particle self-consistency (relative RMS difference of the posterior means from M=4096, pooled):")
    for lam in LAMS:
        parts = []
        for M in MS[:-1]:
            v = []
            for s in SEEDS:
                a, b = pm / f"d4_lam{lam:.1f}_s{s}_M{M}.npz", pm / f"d4_lam{lam:.1f}_s{s}_M4096.npz"
                if a.exists() and b.exists():
                    za, zb = np.load(a), np.load(b)
                    num = sum(float(((za[k] - zb[k]) ** 2).sum()) for k in zb.files)
                    den = sum(float((zb[k] ** 2).sum()) for k in zb.files)
                    v.append(np.sqrt(num / den))
            parts.append(f"M={M} {np.median(v):.4f}" if len(v) == len(SEEDS) else f"M={M} missing")
        print(f"  lam={lam}: " + "  ".join(parts))
    for arm in ("prod", "tree"):
        r = D.all[D.all.arm == arm]
        if "at_cap" in r and len(r):
            caps = r.at_cap.astype(str).str.split(";").explode().astype(float)
            print(f"{arm}: factors whose selected checkpoint is the last of the ladder {int(caps.sum())}/{len(caps)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    D = Data(Path(ap.parse_args(argv).outputs))
    ok = gates(D)
    coverage(D)
    print()
    p1(D)
    p2(D)
    p3(D)
    p4(D)
    descriptive(D)
    print(f"\n(gates {'passed' if ok else 'FAILED: verdicts are provisional'})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
