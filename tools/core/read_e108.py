#!/usr/bin/env python
"""E108 — the predeclared read (experiments/registry/E108.json): gates G1-G2, predictions P1-P5, and the DSM table.

Inputs (all frozen): outputs/hpc_E108/arms.csv (the transformer), E83's outputs/hpc_E83_h*/arms.csv (every other arm of
Figure 7, the same bundles) and E89's outputs/E89/dsm.csv (the DSM table Figure 7 reads).

Writes outputs/E108_dsm/dsm.csv with E89's formula and columns (source E108, cell fgn, family = H), as E86_dsm and E91_dsm
did, so the figure can add the transformer next to E89's E83 rows.

    python tools/core/read_e108.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "core"))
import e89_dsm_rescore as e89

N = 2048
HURST = (0.3, 0.5, 0.6, 0.7, 0.8, 0.9)
SEEDS = tuple(range(8))
OUT = ROOT / "outputs" / "E108_dsm"


def dsm(rows: pd.DataFrame, source: str) -> pd.DataFrame:
    """E89's DSM table for E83-format rows (failed rows dropped here, counted against in the predictions)."""
    ok = rows[rows.failed.fillna(0) == 0]
    return e89.dsm_table(e89._per_level(ok, source, cell="fgn", family_col="hurst"))


def excess(table: pd.DataFrame, arm: str) -> pd.Series:
    d = table[(table.arm == arm) & (table.n_chains == N)].copy()
    d["hurst"] = d.family.astype(float)
    return d.set_index(["hurst", "seed"]).excess


def below(a: pd.Series, b: pd.Series, H: float) -> int:
    """Seeds where a < b at H; a missing or failed cell of a counts against."""
    return sum(1 for s in SEEDS if (H, s) in a.index and (H, s) in b.index and a[(H, s)] < b[(H, s)])


def main() -> None:
    new = e89._cat("hpc_E108*/arms.csv")
    new = new[new.n_chains == N]
    old = e89._cat("hpc_E83_h*/arms.csv")
    old = old[old.n_chains == N]

    # G1: the same data as E83, by bundle hash, for every (H, seed)
    k = ["hurst", "seed"]
    a = new[k + ["val_bundle", "test_bundle"]].drop_duplicates()
    b = old[k + ["val_bundle", "test_bundle"]].drop_duplicates()
    m = a.merge(b, on=k, suffixes=("_108", "_83"))
    g1 = len(m) == len(HURST) * len(SEEDS) and bool((m.val_bundle_108 == m.val_bundle_83).all()
                                                     and (m.test_bundle_108 == m.test_bundle_83).all())
    print(f"G1 same bundles as E83: {len(m)}/{len(HURST) * len(SEEDS)} (H, seed) matched -> {'ok' if g1 else 'FAIL'}")

    # G2: this reader's DSM function reproduces E89's table on E83's own window rows
    mine = excess(dsm(old, "E83"), "window")
    e89t = pd.read_csv(ROOT / "outputs" / "E89" / "dsm.csv")
    theirs = excess(e89t[(e89t.source == "E83") & (e89t.cell == "fgn")], "window")
    j = pd.concat([mine.rename("mine"), theirs.rename("e89")], axis=1).dropna()
    rel = float((abs(j.mine - j.e89) / j.e89).max()) if len(j) else np.inf
    g2 = len(j) == len(HURST) * len(SEEDS) and rel < 1e-12
    print(f"G2 E89 reproduced on E83 window rows: {len(j)} fits, worst relative difference {rel:.1e} -> "
          f"{'ok' if g2 else 'FAIL'}")

    table = dsm(new, "E108")
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "dsm.csv", index=False)
    n_failed = int(new.drop_duplicates(k).failed.fillna(0).sum())
    print(f"wrote {OUT / 'dsm.csv'}: {len(table)} fits ({n_failed} failed cells)")

    tr = excess(table, "transformer")
    e83t = e89t[(e89t.source == "E83") & (e89t.cell == "fgn")]
    first, pair = excess(e83t, "first"), excess(e83t, "pair")
    window, mlp = excess(e83t, "window"), excess(e83t, "mlp")

    res = {}
    res["P1"] = below(first, tr, 0.5) >= 7
    p2 = {H: below(tr, mlp, H) for H in HURST}
    res["P2"] = all(v >= 7 for v in p2.values())
    p3 = {H: below(tr, first, H) for H in (0.7, 0.8, 0.9)}
    res["P3"] = all(v >= 6 for v in p3.values())
    res["P4"] = below(tr, window, 0.9) >= 6
    res["P5"] = below(pair, tr, 0.6) >= 6
    print(f"P1 first < transformer at H=0.5: {below(first, tr, 0.5)}/8 -> {'confirmed' if res['P1'] else 'FALSIFIED'}")
    print(f"P2 transformer < MLP, seeds per H: {p2} -> {'confirmed' if res['P2'] else 'FALSIFIED'}")
    print(f"P3 transformer < first, seeds per H: {p3} -> {'confirmed' if res['P3'] else 'FALSIFIED'}")
    print(f"P4 transformer < window at H=0.9: {below(tr, window, 0.9)}/8 -> {'confirmed' if res['P4'] else 'FALSIFIED'}")
    print(f"P5 pair < transformer at H=0.6: {below(pair, tr, 0.6)}/8 -> {'confirmed' if res['P5'] else 'FALSIFIED'}")

    # D1: medians per H, every arm of Figure 7
    med = pd.DataFrame({name: s.groupby(level=0).median() for name, s in
                        [("first", first), ("pair", pair), ("window", window), ("mlp", mlp), ("transformer", tr)]})
    print("\nD1 median DSM excess over 8 seeds, n = 2048:")
    print(med.to_string(float_format=lambda v: f"{v:.3e}"))
    # D2: checkpoints and wall time
    c = new.drop_duplicates(k)
    print(f"\nD2 transformer checkpoint counts: {c.checkpoint.value_counts().sort_index().to_dict()}, "
          f"at cap {int(c.at_cap.astype(str).str.lower().isin(['true', '1', '1.0']).sum())}/{len(c)}, "
          f"wall median {c.wall.median():.0f} s")


if __name__ == "__main__":
    main()
