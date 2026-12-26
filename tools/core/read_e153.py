#!/usr/bin/env python3
"""Reads E153 (the alanine kernel's training budget) as registered in experiments/registry/E153.json: gates G1-G3, then P1-P4,
then D1-D3. Written before any E153 output existed. Exit 0 if every gate passes, 1 if one fails, 2 if files are missing.

    PYTHONPATH=src python3 tools/core/read_e153.py [--new outputs/hpc_E153] [--old outputs] [--nets outputs/E147_read/chosen.csv]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SIZES, SEEDS, BUDGETS = (16, 64, 256, 1024, 4096), tuple(range(8)), (4000, 16000, 64000)


def old_losses(old: Path) -> pd.DataFrame:
    d = pd.read_csv(old / "hpc_E106_kern_2d/kernels.csv", low_memory=False)
    d = d[(d.dataset == "alanine") & (d.arm == "ours") & (d.metric == "dsm") & (d.level == -1)]
    return d.pivot(index=["n_req", "seed"], columns="L", values="value").rename_axis(["n", "seed"]).add_prefix("dsm_")


def choose(d: pd.DataFrame) -> pd.DataFrame:
    """Per (n, seed): the budget with the lowest validation loss, ties to the shorter."""
    ok = d[d.failed == 0].sort_values(["val", "budget"])
    return ok.groupby(["n", "seed"]).first()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--new", default=str(REPO / "outputs/hpc_E153"))
    ap.add_argument("--old", default=str(REPO / "outputs"))
    ap.add_argument("--nets", default=str(REPO / "outputs/E147_read/chosen.csv"))
    a = ap.parse_args()
    f = Path(a.new) / "fits.csv"
    if not f.exists():
        print("missing:", f)
        raise SystemExit(2)
    d, old, fails = pd.read_csv(f), old_losses(Path(a.old)), []

    def gate(name, ok, text):
        print(f"{name} {'PASS' if ok else 'FAIL'}  {text}")
        if not ok:
            fails.append(name)

    def verdict(name, ok, text):
        print(f"{name} {'CONFIRMED' if ok else 'FALSIFIED'}  {text}")

    # gates
    s = d[(d.budget == 4000) & (d.failed == 0)].set_index(["n", "seed"]).dsm_32
    rel = 100 * (s / old.dsm_32 - 1).abs()
    big = rel[rel.index.get_level_values("n") >= 256].dropna()
    gate("G1", len(big) == 24 and big.median() <= 0.05 and big.max() <= 0.3,
         f"budget 4,000 against E106, n >= 256: median {big.median():.4f}%, largest {big.max():.4f}% over {len(big)} fits")
    small = rel[rel.index.get_level_values("n") <= 64].dropna()
    print("   n <= 64 (listed only):", ", ".join(f"n{n} s{k} {v:.2f}%" for (n, k), v in small.items() if v > 0.3) or "all within 0.3%")
    g = d.grid_check.dropna()
    gate("G2", len(g) == 15 and 100 * g.max() <= 0.05, f"grid of 64 x 64 against 48 x 48: largest change {100 * g.max():.4f}% over {len(g)} kernels")
    want = {(n, k, b) for n in SIZES for k in SEEDS for b in BUDGETS}
    have = set(map(tuple, d[(d.failed == 0) & np.isfinite(d.dsm_32.astype(float))][["n", "seed", "budget"]].to_numpy().tolist()))
    gate("G3", have == want and len(d) == 120, f"{len(have & want)} of 120 fits with a finite test loss; missing or failed: {sorted(want - have)[:6]}")

    # predictions
    c = choose(d)
    new, was = c.dsm_32.groupby("n").median(), old.dsm_32.groupby("n").median()
    ch = 100 * (new / was - 1)
    verdict("P1", ch[[16, 64]].abs().max() < 1, f"change of the median: n = 16 {ch[16]:+.2f}%, n = 64 {ch[64]:+.2f}%")
    b = ch[[256, 1024, 4096]]
    verdict("P2", bool((b < 0).all() and (b > -0.5).all()), "change of the median: " + ", ".join(f"n = {n} {v:+.3f}%" for n, v in b.items()))
    m = d[d.failed == 0].groupby(["n", "budget"]).dsm_32.median().unstack()
    r = 100 * (m[64000] / m[16000] - 1)
    verdict("P3", r[[1024, 4096]].abs().max() < 0.1, "64,000 against 16,000 steps: " + ", ".join(f"n = {n} {v:+.3f}%" for n, v in r.items()))
    if Path(a.nets).exists():
        t = pd.read_csv(a.nets)
        t = t[(t.family == "alanine") & (t.arm == "transformer")]
        t = t.set_index(["n", "seed"]).test
        wins = {n: int((c.dsm_32[n] < t[n].reindex(c.dsm_32[n].index)).sum()) for n in (256, 1024, 4096)}
        verdict("P4", min(wins.values()) >= 6, "kernel below E147's transformer: " + ", ".join(f"n = {n} {w}/8" for n, w in wins.items()))
        for n in SIZES:
            print(f"   n = {n}: kernel {c.dsm_32[n].median():.5f}, transformer {t[n].median():.5f}")
    else:
        print("P4 waits for E147")

    # descriptive
    print("\nD1 median (25th, 75th percentile) of the test loss")
    for L in (32, 96):
        for n in SIZES:
            q = {("E106"): old[f"dsm_{L}"][n], **{f"{x:,}": d[(d.budget == x) & (d.n == n) & (d.failed == 0)][f"dsm_{L}"] for x in BUDGETS}, "chosen": c[f"dsm_{L}"][n]}
            print(f"  L {L} n {n:5d}  " + "  ".join(f"{k} {v.median():.5f} ({v.quantile(.25):.5f}, {v.quantile(.75):.5f})" for k, v in q.items()))
    print("\nD2 chosen budget and checkpoint per seed")
    for n in SIZES:
        print(f"  n {n:5d}  " + "  ".join(f"{int(x.budget)}:{int(x.checkpoint)}" for x in c.loc[n].itertuples()))
    print("\nD3 share with phi > 0 under the kernel's stationary law, in the training clips; n = 4096")
    for k in range(4):
        print(f"  seed {k}  " + "  ".join(f"{int(x.budget)}: {100 * x.rare:.2f}%" for x in d[(d.n == 4096) & (d.seed == k)].sort_values("budget").itertuples())
              + f"  chosen {100 * c.rare[4096, k]:.2f}%  clips {100 * c.rare_train[4096, k]:.2f}%")
    out = Path(a.new).parent / "E153_read"
    out.mkdir(exist_ok=True)
    c.reset_index().drop(columns=["val_curve"]).to_csv(out / "chosen.csv", index=False)
    if abs(ch[4096]) > 0.2:
        print("\nn = 4096 changed by more than 0.2%: the alanine arms of E109, E110 and E126 are rerun (use_in_the_paper)")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
