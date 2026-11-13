"""Read E81 against its registered predictions (experiments/registry/E81.json).

    python tools/core/read_e81.py        # gates G1-G2, then P1-P5; exit 1 if a gate fails

Written before any E81 output existed. A cell is one data set: "phi2=<value>" for E62's second-order chains, "regime"
for E73's hidden-regime chain. A failed or missing row counts against every prediction it enters (NaN compares False).
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (0, 1, 2, 3)
SIZES = (512, 2048)
PHI2 = (0.0, 0.1, 0.2, 0.3, 0.4, 0.6)
ARMS = ("first_clean", "bigru", "window", "hybrid_bigru", "hybrid_window")
CELLS = tuple(f"phi2={p:g}" for p in PHI2) + ("regime",)


def _cell(df: pd.DataFrame) -> pd.Series:
    if "phi2" in df and df.phi2.notna().any():
        return df.phi2.map(lambda p: f"phi2={float(p):g}")
    return pd.Series("regime", index=df.index)


def load(ar2="outputs/hpc_E81_ar2/arms.csv", regime="outputs/hpc_E81_regime/regime.csv") -> pd.DataFrame:
    """One row per (cell, seed, N, arm): the pooled test error (NaN for a failed fit)."""
    parts = []
    for pattern in (ar2, regime):
        for p in sorted(glob.glob(str(ROOT / pattern))):
            d = pd.read_csv(p)
            parts.append(d.assign(cell=_cell(d)))
    if not parts:
        raise SystemExit("no E81 output found")
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates(["cell", "seed", "n_chains", "arm"]).copy()
    df["risk"] = np.where(df.failed == 0, df.risk_pooled, np.nan)
    return df


def frozen_bundles() -> dict:
    """{(cell, seed): test-bundle hash} of the frozen E62 and E73 rows."""
    out = {}
    for p in sorted(glob.glob(str(ROOT / "outputs/hpc_E62_p*/arms.csv"))):
        d = pd.read_csv(p).drop_duplicates(["phi2", "seed"])
        for phi2, seed, b in zip(d.phi2, d.seed, d.test_bundle):
            out[(f"phi2={float(phi2):g}", int(seed))] = str(b)
    p73 = ROOT / "outputs/hpc_E73_regime/regime.csv"
    if p73.exists():
        d = pd.read_csv(p73).drop_duplicates(["seed"])
        for seed, b in zip(d.seed, d.test_bundle):
            out[("regime", int(seed))] = str(b)
    return out


def table(df: pd.DataFrame, cells=CELLS, sizes=SIZES, arms=ARMS, seeds=SEEDS) -> pd.DataFrame:
    """risk[(cell, N, arm)] by seed; NaN where a row is missing or failed."""
    t = df.set_index(["cell", "n_chains", "arm", "seed"]).risk
    idx = pd.MultiIndex.from_product([cells, sizes, arms, seeds], names=["cell", "n_chains", "arm", "seed"])
    return t.reindex(idx).unstack("seed")


def gates(df: pd.DataFrame, frozen: dict, cells=CELLS, sizes=SIZES, seeds=SEEDS) -> dict:
    first = df[df.arm == "first_clean"].set_index(["cell", "seed", "n_chains"]).risk
    worst, n_checked = 0.0, 0
    for arm in ("hybrid_bigru", "hybrid_window"):
        h = df[df.arm == arm]
        for cell, seed, n, r0 in zip(h.cell, h.seed, h.n_chains, h.risk_ckpt0):
            ref = first.get((cell, seed, n), np.nan)
            rel = abs(float(r0) - float(ref)) / float(ref) if np.isfinite(ref) and np.isfinite(r0) else np.inf
            worst, n_checked = max(worst, rel), n_checked + 1
    want = len(cells) * len(sizes) * len(seeds) * 2
    g1 = bool(n_checked == want and worst <= 1e-6)
    mism = [(c, int(s)) for c, s, b in zip(df.cell, df.seed, df.test_bundle)
            if (c, int(s)) in frozen and str(b) != frozen[(c, int(s))]]
    covered = all((c, s) in frozen for c in cells for s in seeds)
    return {"G1": g1, "G1_worst": worst, "G1_checked": n_checked, "G2": bool(not mism and covered and len(df) > 0),
            "G2_mismatches": sorted(set(mism))}


def verdicts(df: pd.DataFrame, cells=CELLS, sizes=SIZES, seeds=SEEDS) -> dict:
    tab = table(df, cells, sizes, ARMS, seeds)
    mean = tab.mean(axis=1, skipna=False)

    def m(cell, n, arm):
        return float(mean.get((cell, n, arm), np.nan))

    def row(cell, n, arm):
        return tab.loc[(cell, n, arm)].to_numpy(dtype=float)

    p1 = bool(all(m("phi2=0", n, "hybrid_bigru") <= 1.10 * m("phi2=0", n, "first_clean") for n in sizes))
    repair_cells = [c for c in cells if c == "regime" or float(c.split("=")[1]) >= 0.3]
    p2 = bool(all((row(c, n, "hybrid_bigru") < row(c, n, "first_clean")).all() for c in repair_cells for n in sizes))
    p3 = bool(all(m(c, n, "hybrid_bigru") <= 1.05 * m(c, n, "bigru") for c in cells for n in sizes))
    between = {}
    for c in ("phi2=0.1", "phi2=0.2"):
        h, f, b = row(c, 2048, "hybrid_bigru"), row(c, 2048, "first_clean"), row(c, 2048, "bigru")
        between[c] = int(((h < f) & (h < b)).sum())
    p4 = bool(all(v >= 3 for v in between.values()))
    p5 = bool(all(m(c, n, "hybrid_window") < m(c, n, "window") for c in cells for n in sizes))
    return {"P1": p1, "P2": p2, "P3": p3, "P4": p4, "P5": p5, "between_wins": between, "means": mean}


def main() -> int:
    df = load()
    g = gates(df, frozen_bundles())
    print(f"G1 the untrained hybrid is BP: worst relative difference {g['G1_worst']:.2e} over {g['G1_checked']} fits "
          f"-> {'pass' if g['G1'] else 'FAIL'}")
    print(f"G2 pairing with E62's and E73's test bundles: {'pass' if g['G2'] else 'FAIL'} {g['G2_mismatches'][:6]}")
    v = verdicts(df)
    print({k: ("CONFIRMED" if x else "FALSIFIED") for k, x in v.items() if k.startswith("P")})
    print("wins of hybrid_bigru over both, N = 2048:", v["between_wins"])
    print(v["means"].unstack("arm").round(4).to_string())
    hyb = df[df.arm.isin(("hybrid_bigru", "hybrid_window"))]
    print("selected checkpoints of the hybrids (median):")
    print(hyb.groupby(["cell", "n_chains", "arm"]).checkpoint.median().unstack("arm").to_string())
    return 0 if (g["G1"] and g["G2"]) else 1


if __name__ == "__main__":
    sys.exit(main())
