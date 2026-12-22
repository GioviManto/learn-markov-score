#!/usr/bin/env python
"""E107 part B -- the predeclared read (experiments/registry/E107.json, part B amendment of 22 Dec 2026): G4, P7, P8, D3.

The three-lag neural kernel nk3_h32 on fGn (d = 32, H in 0.3, 0.6-0.9, seeds 0-7, n in 512, 2048) against floor_3 (the
calibration), E105's pair-state neural kernel nk2_h32 and E83's radius-4 window CNN, all on E83's test bundles.

Written on 22 Dec 2026 BEFORE any part B output existed (the job had not been submitted). Part A's reader, read_e107.py,
is unchanged.

Inputs (frozen): outputs/hpc_E107_nk3/{arms.csv, g4.csv}; outputs/hpc_E105_*/arms.csv (nk2_h32);
outputs/hpc_E83_h*/arms.csv (window); experiments/registry/E107.json (calibration_2026_12_01: floor_3).

Conventions fixed here, before the data:
  * One row per fit (the per-level rows collapsed; the pooled risk); a FAILED fit is NaN.
  * Seed means need all eight seeds finite; a win needs both rows finite and a strictly lower pooled risk (a missing
    or FAILED row is a loss).
  * Exit status 1 if G4 fails or an input is missing; predictions print verdicts and do not set the exit status.

    PYTHONPATH=src python tools/core/read_e107b.py
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _jgb_review import ROOT, one_per_fit, seed_mean, seed_values, verdict, wins  # noqa: E402

SEEDS = tuple(range(8))
H_B = (0.3, 0.6, 0.7, 0.8, 0.9)
SIZES = (512, 2048)
G4_TOL = 2e-2
ARM = "nk3_h32"


def floors(root: Path) -> dict:
    c = json.loads((root / "experiments/registry/E107.json").read_text())["calibration_2026_12_01"]
    return {int(k): dict(zip(c["H"], v)) for k, v in c["floor_k_by_order"].items()}


def _cat(paths):
    return pd.concat([pd.read_csv(p, low_memory=False) for p in paths], ignore_index=True) if paths else None


class Data:
    def __init__(self, outputs: Path, root: Path = ROOT):
        o = outputs / "hpc_E107_nk3"
        e105 = sorted(glob.glob(str(outputs / "hpc_E105_*" / "arms.csv")))
        e83 = sorted(glob.glob(str(outputs / "hpc_E83_h*" / "arms.csv")))
        miss = [str(p) for p in (o / "arms.csv", o / "g4.csv") if not p.exists()]
        miss += [] if e105 else ["outputs/hpc_E105_*/arms.csv"]
        miss += [] if e83 else ["outputs/hpc_E83_h*/arms.csv"]
        if miss:
            print("missing input: " + ", ".join(miss))
            sys.exit(1)
        nk3 = pd.read_csv(o / "arms.csv", low_memory=False)
        nk3["hurst"] = nk3.hurst.round(2)
        self.nk3 = one_per_fit(nk3, ["hurst", "seed", "n_chains", "arm"])
        self.g4 = pd.read_csv(o / "g4.csv")
        a = _cat(e105)
        a = a[(a.d == 32) & (a.arm == "nk2_h32") & a.n_chains.isin(SIZES)].copy()
        b = _cat(e83)
        b = b[(b.arm == "window") & b.n_chains.isin(SIZES)].copy()
        b["arm"] = "window_r4"
        ref = pd.concat([a, b], ignore_index=True, sort=False)
        ref["hurst"] = ref.hurst.round(2)
        self.ref = one_per_fit(ref, ["hurst", "seed", "n_chains", "arm"])
        self.floor = floors(root)

    def vals(self, arm, H, n):
        d = self.nk3 if arm == ARM else self.ref
        return seed_values(d, SEEDS, hurst=H, arm=arm, n_chains=n)


def gate_g4(D: Data):
    parts, ok = [], True
    for H in H_B:
        r = D.g4[np.isclose(D.g4.hurst, H)]
        v = float(r.rel_diff.iloc[0]) if len(r) == 1 else np.nan
        ok &= bool(np.isfinite(v) and v < G4_TOL)
        parts.append(f"H={H}: {v:.2e}" if np.isfinite(v) else f"H={H}: missing")
    return ok, "31 vs 61 points, pooled relative difference " + "; ".join(parts)


def coverage(D: Data):
    present = sum(int(np.isfinite(D.vals(ARM, H, n)).sum()) for H in H_B for n in SIZES)
    total = len(H_B) * len(SIZES) * len(SEEDS)
    print(f"coverage: nk3 fits with a finite pooled risk {present}/{total} (missing or FAILED count against)")
    same = tot = 0
    if "test_bundle" in D.nk3 and "test_bundle" in D.ref:
        for H in H_B:
            for s in SEEDS:
                for n in SIZES:
                    a = D.nk3[(D.nk3.hurst == H) & (D.nk3.seed == s) & (D.nk3.n_chains == n)]
                    b = D.ref[(D.ref.hurst == H) & (D.ref.seed == s) & (D.ref.n_chains == n) & (D.ref.arm == "nk2_h32")]
                    if len(a) and len(b):
                        tot += 1
                        same += int(a.test_bundle.iloc[0] == b.test_bundle.iloc[0])
    print(f"consistency: nk3 and nk2_h32 on the same test bundle in {same}/{tot} (H, seed, n)")


def p7(D: Data):
    parts, ok = [], True
    for H in H_B:
        v3, v2 = D.vals(ARM, H, 2048), D.vals("nk2_h32", H, 2048)
        ratio = seed_mean(v3) / D.floor[3][H]
        w = wins(v3, v2)
        ok &= bool(np.isfinite(ratio) and 0.95 <= ratio <= 1.8 and w >= 7)
        parts.append(f"H={H} ratio {ratio:.3f} wins {w}/8")
    return verdict("P7", ok, "n=2048, nk3 / floor_3 in [0.95, 1.8] and beats nk2_h32 in >= 7/8 | " + "; ".join(parts))


def p8(D: Data):
    parts, ok = [], True
    for H in (0.3, 0.7, 0.8, 0.9):
        w = wins(D.vals(ARM, H, 2048), D.vals("window_r4", H, 2048))
        ok &= w >= 6
        parts.append(f"H={H} {w}/8")
    return verdict("P8", ok, "n=2048, nk3 beats the radius-4 window in >= 6/8 | " + "; ".join(parts))


def d_tables(D: Data):
    print("\nD1/D2 seed-mean pooled risk (nk3, nk2_h32, window_r4) and nk3 / floor_3:")
    for n in SIZES:
        for H in H_B:
            m = {a: seed_mean(D.vals(a, H, n)) for a in (ARM, "nk2_h32", "window_r4")}
            print(f"  n={n:>4} H={H}: " + "  ".join(f"{a} {v:.4f}" for a, v in m.items())
                  + f"  | nk3/floor_3 {m[ARM] / D.floor[3][H]:.3f}  floor_2 {D.floor[2][H]:.4f} floor_3 {D.floor[3][H]:.4f}")


def d3(D: Data):
    if not {"coef1", "yw1"} <= set(D.nk3.columns):
        print("\nD3: coefficient columns missing")
        return
    print("\nD3 nk3's conditional-mean coefficients (lags 1, 2, 3; seed mean at n=2048) against Yule-Walker:")
    for H in H_B:
        r = D.nk3[(D.nk3.hurst == H) & (D.nk3.n_chains == 2048)]
        if not len(r):
            print(f"  H={H}: no rows")
            continue
        c = [r[f"coef{i}"].mean() for i in (1, 2, 3)]
        y = [r[f"yw{i}"].iloc[0] for i in (1, 2, 3)]
        print(f"  H={H}: nk3 " + " ".join(f"{v:+.3f}" for v in c) + " | YW " + " ".join(f"{v:+.3f}" for v in y))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    D = Data(Path(ap.parse_args(argv).outputs))
    ok, msg = gate_g4(D)
    print(f"G4 grid check: {msg} -> {'PASS' if ok else 'FAIL'}")
    coverage(D)
    print()
    p7(D)
    p8(D)
    d_tables(D)
    d3(D)
    print(f"\n(gate {'passed' if ok else 'FAILED: verdicts are provisional'})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
