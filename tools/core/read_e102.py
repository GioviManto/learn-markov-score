#!/usr/bin/env python
"""E102 -- the predeclared read (experiments/registry/E102.json, amendment of 22 Dec 2026): G1, G3, P1, P2, P4, P5,
D1, D2. P3 and D3 (tensor train) are withdrawn.

Order-p chains (p = 1, 2, 3; mixture innovation; seeds 0-3): the dense grid with the true kernel at coarser grids, and an
order-q discrete-state HMM (q = p, p - 1; C in 4, 8, 16, 32; n in 256, 2048) fitted by EM, each against the order-p
reference (G = 141 at p = 1, 2; 101 at p = 3).

Written on 22 Dec 2026 BEFORE any E102 output existed (the job had not been submitted).

Inputs (frozen): outputs/hpc_E102/{ref.csv, arms.csv}.

Conventions fixed here, before the data:
  * One row per cell (the per-level rows collapsed; the pooled risk). A FAILED row is NaN.
  * "Seed medians": the median over seeds 0-3, NaN unless all four are finite, so a missing or FAILED cell makes the
    prediction fail. P1's ratio is the median over seeds of the per-seed DSM-loss ratio L(G) / L(reference) (paired:
    the same test bundle).
  * P5's slope is the least-squares slope of log(seed-median wall time per site) on log(G) over the ladder, the
    reference's own cell standing for its grid.
  * Exit status 1 if G1 fails or an input is missing. G3 and the predictions print verdicts and do not set it.

    PYTHONPATH=src python tools/core/read_e102.py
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
ORDERS = (1, 2, 3)
REF_GRID = {1: 141, 2: 141, 3: 101}
LADDER = {1: (31, 41, 61, 101, 141), 2: (31, 41, 61, 101, 141), 3: (31, 41, 61, 101)}
CS = (4, 8, 16, 32)
SIZES = (256, 2048)
G1_TOL = 1e-2
KEYS = ["part", "arm", "p", "q", "C", "grid", "seed", "n_chains"]


def qs(p):
    return tuple(q for q in (p, p - 1) if q >= 1)


class Data:
    def __init__(self, outputs: Path):
        o = outputs / "hpc_E102"
        miss = [str(x) for x in (o / "ref.csv", o / "arms.csv") if not x.exists()]
        if miss:
            print("missing input: " + ", ".join(miss))
            sys.exit(1)
        d = pd.concat([pd.read_csv(o / "ref.csv", low_memory=False), pd.read_csv(o / "arms.csv", low_memory=False)],
                      ignore_index=True, sort=False)
        for c in KEYS:
            if c not in d:
                d[c] = np.nan
        self.all = one_per_fit(d, KEYS)
        self.all["dsm"] = self.all.dsm_pooled
        if "failed" in self.all:
            self.all.loc[self.all.failed.fillna(0).astype(int) == 1, "dsm"] = np.nan

    def sel(self, **w):
        m = np.ones(len(self.all), bool)
        for k, v in w.items():
            m &= (self.all[k] == v).to_numpy()
        return self.all[m]

    def vals(self, col="risk", **w):
        s = self.sel(**w).set_index("seed")[col]
        return np.array([s.get(i, np.nan) for i in SEEDS], dtype=float)

    def med(self, col="risk", **w):
        v = self.vals(col, **w)
        return float(np.median(v)) if np.all(np.isfinite(v)) else float("nan")

    def dense(self, p, G, col="risk"):
        """The dense grid at G, or the reference's own cell at the reference grid."""
        if G == REF_GRID[p]:
            return self.vals(col, arm="ref", p=p)
        return self.vals(col, arm="dense", p=p, grid=G)


def _m(v):
    return float(np.median(v)) if np.all(np.isfinite(v)) else float("nan")


def gates(D: Data):
    ok = True
    for p in (2, 3):
        r = D.sel(part="g1", p=p)
        v = float(r.risk.iloc[0]) if len(r) == 1 else float("nan")
        good = bool(np.isfinite(v) and v < G1_TOL)
        ok &= good
        hi = int(r.grid_hi.iloc[0]) if len(r) == 1 and "grid_hi" in r else 0
        print(f"G1 p={p}: G={REF_GRID[p]} against {hi} points, pooled relative difference {v:.2e} (< 1e-2) -> "
              f"{'PASS' if good else 'FAIL'}")
    print("G2 timing: one core per cell, all cells in one job on one node (amended; not an exclusive node)")
    return ok


def coverage(D: Data):
    total = bad = 0
    for p in ORDERS:
        for G in LADDER[p]:
            v = D.dense(p, G)
            total += len(v); bad += int((~np.isfinite(v)).sum())
        for q in qs(p):
            for C in CS:
                for n in SIZES:
                    v = D.vals(arm="hmm", p=p, q=q, C=C, n_chains=n)
                    total += len(v); bad += int((~np.isfinite(v)).sum())
    good = bad == 0
    print(f"G3 coverage: {total - bad}/{total} registered cells present and finite -> {'PASS' if good else 'FAIL'}")
    same = tot = 0
    for p in ORDERS:
        for s in SEEDS:
            r = D.all[(D.all.p == p) & (D.all.seed == s) & (D.all.part != "g1")]
            if len(r):
                tot += 1
                same += int(r.test_bundle.nunique() == 1)
    print(f"consistency: every arm on one test bundle in {same}/{tot} (p, seed)")
    return good


def p1(D: Data):
    parts, ok = [], True
    for p, G in ((2, 61), (3, 41)):
        ratio = _m(D.dense(p, G, "dsm") / D.dense(p, REF_GRID[p], "dsm"))
        ok &= bool(np.isfinite(ratio) and ratio <= 1.05)
        parts.append(f"p={p}: L({G}) / L({REF_GRID[p]}) = {ratio:.4f}")
    return verdict("P1", ok, "DSM loss within 5% of the reference's | " + "; ".join(parts))


def p2(D: Data):
    e61, w61 = _m(D.dense(3, 61)), _m(D.dense(3, 61, "wall_per_site"))
    parts, ok = [], False
    for C in CS:
        e = D.med(arm="hmm", p=3, q=3, C=C, n_chains=2048)
        w = D.med("wall_per_site", arm="hmm", p=3, q=3, C=C, n_chains=2048)
        hit = bool(np.isfinite(e) and np.isfinite(w) and e <= 1.5 * e61 and w <= w61 / 10)
        ok |= hit
        parts.append(f"C={C}: err {e:.4f} (x{e / e61:.1f} of dense 61), wall {w:.2e} (dense 61 / {w61 / w:.1f})")
    return verdict("P2", ok, f"p=3 n=2048: some C with err <= 1.5 x dense-61 ({e61:.2e}) and wall <= 1/10 of it | "
                   + "; ".join(parts))


def p4(D: Data):
    parts, ok = [], True
    for p in (2, 3):
        lo = np.nanmin([D.med(arm="hmm", p=p, q=p, C=C, n_chains=2048) for C in CS] + [np.nan])
        lo1 = np.nanmin([D.med(arm="hmm", p=p, q=p - 1, C=C, n_chains=2048) for C in CS] + [np.nan])
        allf = all(np.isfinite(D.med(arm="hmm", p=p, q=q, C=C, n_chains=2048)) for q in (p, p - 1) for C in CS)
        ratio = lo1 / lo
        ok &= bool(allf and np.isfinite(ratio) and ratio >= 2)
        parts.append(f"p={p}: best order-{p - 1} {lo1:.4f} / best order-{p} {lo:.4f} = {ratio:.2f}")
    return verdict("P4", ok, "n=2048, ratio >= 2 | " + "; ".join(parts))


def p5(D: Data):
    parts, ok = [], True
    for p in ORDERS:
        w = np.array([_m(D.dense(p, G, "wall_per_site")) for G in LADDER[p]])
        if not np.all(np.isfinite(w)):
            ok = False
            parts.append(f"p={p}: wall time missing")
            continue
        slope = float(np.polyfit(np.log(LADDER[p]), np.log(w), 1)[0])
        good = (p + 1) / 1.5 <= slope <= 1.5 * (p + 1)
        ok &= good
        parts.append(f"p={p}: slope {slope:.2f} (in [{(p + 1) / 1.5:.2f}, {1.5 * (p + 1):.2f}])")
    return verdict("P5", ok, "dense wall time per site ~ G^(p+1) | " + "; ".join(parts))


def descriptive(D: Data):
    print("\nD1 seed medians: relative score error | wall time per site (s) | DSM loss")
    for p in ORDERS:
        for G in LADDER[p]:
            print(f"  p={p} dense G={G:>3}: {_m(D.dense(p, G)):.4f} | {_m(D.dense(p, G, 'wall_per_site')):.2e} | "
                  f"{_m(D.dense(p, G, 'dsm')):.5f}  (message {G ** p:.1e} floats)")
        for q in qs(p):
            for n in SIZES:
                row = [f"C={C} {D.med(arm='hmm', p=p, q=q, C=C, n_chains=n):.4f}|"
                       f"{D.med('wall_per_site', arm='hmm', p=p, q=q, C=C, n_chains=n):.1e}" for C in CS]
                print(f"  p={p} hmm q={q} n={n:>4}: " + "  ".join(row))
    h = D.all[D.all.arm == "hmm"]
    if len(h) and "checkpoint" in h:
        print(f"\nhmm fits whose selected checkpoint is the last of the ladder: {int((h.checkpoint == 200).sum())}/{len(h)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    D = Data(Path(ap.parse_args(argv).outputs))
    ok = gates(D)
    coverage(D)
    print()
    p1(D)
    p2(D)
    print("  P3: WITHDRAWN (tensor train not built; amendment of 22 Dec 2026)")
    p4(D)
    p5(D)
    descriptive(D)
    print(f"\n(gate {'passed' if ok else 'FAILED: verdicts are provisional'})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
