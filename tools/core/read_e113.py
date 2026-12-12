#!/usr/bin/env python
"""Read E113 (the mixture and the MDN refitted as E30, kernels kept) exactly as registered (E113.json).

Written on 12 Dec 2026 before any E113 output existed. Inputs: outputs/hpc_E113*/kernels.csv (+ verify.json),
outputs/hpc_E30_s*/joint.csv (G1), outputs/hpc_E56_s*/kernels.csv (the neural kernel, P1-P3).

    PYTHONPATH=src python tools/core/read_e113.py        # prints G1-G2, P1-P4, D1, D3

Seed-paired counts compare two arms on the same (seed, n); a missing or failed cell counts against the prediction.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEEDS = tuple(range(16))
SIZES = (32, 128, 512, 2048)
ARMS = ("em_bp", "mdn")


def _cat(pattern, root=ROOT):
    fs = sorted(glob.glob(str(root / "outputs" / pattern)))
    return pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True) if fs else None


def per_cell(d: pd.DataFrame, extra=("kernel_hellinger", "risk_pooled")) -> pd.DataFrame:
    """One row per (seed, n_chains, arm)."""
    cols = [c for c in extra if c in d.columns]
    return d.drop_duplicates(["seed", "n_chains", "arm"])[["seed", "n_chains", "arm", *cols]]


def g1(mine: pd.DataFrame, e30: pd.DataFrame | None, verify: dict | None) -> tuple[bool, str]:
    if e30 is None or verify is None:
        return False, "G1 FAIL (cannot verify: E30 outputs or verify.json missing)"
    ok_ref = verify.get("worst_rel_sq_ref_diff", np.inf) <= verify.get("rtol", 1e-12)
    a = per_cell(mine).merge(per_cell(e30), on=["seed", "n_chains", "arm"], suffixes=("", "_e30"))
    rel = (a.risk_pooled - a.risk_pooled_e30).abs() / a.risk_pooled_e30.abs()
    n_total = len(SEEDS) * len(SIZES) * len(ARMS)
    frac = float((rel <= 0.02).sum()) / n_total
    ok = bool(ok_ref and frac >= 0.9)
    return ok, (f"G1 {'PASS' if ok else 'FAIL'}: sq_ref max rel diff {verify.get('worst_rel_sq_ref_diff'):.2e}; "
                f"risk within 2% of E30 in {frac:.1%} of {n_total} cells (median rel diff {rel.median():.2e})")


def g2(mine: pd.DataFrame) -> tuple[bool, str]:
    c = per_cell(mine)
    want = {(s, n, a) for s in SEEDS for n in SIZES for a in ARMS}
    have = {(int(r.seed), int(r.n_chains), r.arm) for r in c.itertuples() if np.isfinite(r.kernel_hellinger)}
    ok = want <= have
    return ok, f"G2 {'PASS' if ok else 'FAIL'}: {len(want & have)}/{len(want)} cells with a finite kernel error"


def paired(a: pd.DataFrame, b: pd.DataFrame, n: int) -> int:
    """Seeds at size n where a's kernel error is strictly below b's; missing counts against."""
    x = a[a.n_chains == n].set_index("seed").kernel_hellinger
    y = b[b.n_chains == n].set_index("seed").kernel_hellinger
    return int(sum(1 for s in SEEDS if s in x.index and s in y.index and x[s] < y[s]))


def med(c: pd.DataFrame, n: int) -> float:
    v = c[c.n_chains == n].kernel_hellinger
    return float(v.median()) if len(v) else np.nan


def predictions(mine: pd.DataFrame, e56: pd.DataFrame) -> list[tuple[str, bool, str]]:
    c = per_cell(mine)
    nk = per_cell(e56[(e56.arm == "energy") & (e56.get("failed", 0) == 0)])
    mdn, mix = c[c.arm == "mdn"], c[c.arm == "em_bp"]
    out = []
    w = {n: paired(nk, mdn, n) for n in (512, 2048)}
    out.append(("P1", all(v >= 12 for v in w.values()),
                f"neural kernel closer than the MDN in {w[512]}/16 (n 512), {w[2048]}/16 (n 2048) seeds"))
    r2 = med(mdn, 2048) / med(nk, 2048)
    out.append(("P2", bool(r2 >= 1.2), f"MDN / neural kernel median kernel error at n 2048 = {r2:.3f}"))
    r3 = med(mix, 2048) / med(nk, 2048)
    out.append(("P3", bool(1 / 1.3 <= r3 <= 1.3), f"mixture / neural kernel median kernel error at n 2048 = {r3:.3f}"))
    p4 = {a: (med(c[c.arm == a], 2048), med(c[c.arm == a], 128)) for a in ARMS}
    out.append(("P4", all(v[0] < v[1] for v in p4.values()),
                "; ".join(f"{a}: {v[1]:.4f} (n 128) -> {v[0]:.4f} (n 2048)" for a, v in p4.items())))
    return out


def main() -> int:
    mine = _cat("hpc_E113*/kernels.csv")
    if mine is None:
        raise SystemExit("no outputs/hpc_E113*/kernels.csv yet")
    vf = sorted(glob.glob(str(ROOT / "outputs" / "hpc_E113*" / "verify.json")))
    verify = json.loads(Path(vf[0]).read_text()) if vf else None
    e30, e56 = _cat("hpc_E30_s*/joint.csv"), _cat("hpc_E56_s*/kernels.csv")
    for ok, msg in (g1(mine, e30, verify), g2(mine)):
        print(msg)
    if e56 is None:
        raise SystemExit("outputs/hpc_E56_s*/kernels.csv missing: P1-P3 need the neural kernel")
    for name, ok, msg in predictions(mine, e56):
        print(f"{name} {'CONFIRMED' if ok else 'FALSIFIED'}: {msg}")
    allk = pd.concat([per_cell(mine), per_cell(e56[e56.get("failed", 0) == 0])], ignore_index=True)
    print("D1 median kernel error (stationary-weighted Hellinger):")
    print(allk.pivot_table(index="arm", columns="n_chains", values="kernel_hellinger", aggfunc="median").round(4)
          .to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
