#!/usr/bin/env python
"""Read E114 (memorization on every dataset; proper floors) exactly as registered (E114.json).

Written on 12 Dec 2026 before any E114 output existed. Input: outputs/hpc_E114/e114.csv (E114 runs locally; the
frozen copy lives under the registry's directory name), and outputs/hpc_E110_<ds>/e110.csv for D2.

    PYTHONPATH=src python tools/core/read_e114.py          # prints G1-G2, P1-P3, D1-D3

Rows: part = mem (L 32, one row per cell and arm, arm 'control' = real windows never seen), long (seed 0, every
32-long stretch of the 2048-site samples), floor (seed 0, smallest n). P1-P3 use the (cell, arm) pairs that
reproduce E110 (G1); a missing cell counts against them.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CELLS = {"laplace": ((32, 2048), tuple(range(8))), "field": ((32,), tuple(range(8))),
         "hairpin": ((16, 256), tuple(range(8))), "calcium": ((16, 512), (0, 1, 2, 3)),
         "alanine": ((16, 4096), (0, 1, 2, 3))}
GEN_ARMS = ("kernel", "kernel_chain", "transformer", "window")
KERNELS = ("kernel", "kernel_chain")
NETS = ("transformer", "window")


def arms_of(ds: str) -> tuple:
    return tuple(a for a in GEN_ARMS if not (ds == "alanine" and a == "window"))


def _read(pattern, root=ROOT):
    fs = sorted(glob.glob(str(root / "outputs" / pattern)))
    return pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True) if fs else None


def g1(d: pd.DataFrame) -> tuple[bool, str, pd.DataFrame]:
    m = d[(d.part == "mem") & d.arm.isin(GEN_ARMS)]
    rep = m.reproduced.fillna(0).astype(int)
    frac = float(rep.mean()) if len(m) else 0.0
    bad = m[rep == 0][["dataset", "seed", "n", "arm", "pair_sw2", "pair_sw2_e110"]]
    ok = bool(frac >= 0.95)
    return ok, f"G1 {'PASS' if ok else 'FAIL'}: {int(rep.sum())}/{len(m)} (cell, arm) pairs reproduce E110 ({frac:.1%})", bad


def g2(d: pd.DataFrame) -> tuple[bool, str]:
    want = {(ds, s, n, a) for ds, (sizes, seeds) in CELLS.items() for n in sizes for s in seeds
            for a in (*arms_of(ds), "control")}
    m = d[d.part == "mem"]
    have = {(r.dataset, int(r.seed), int(r.n), r.arm) for r in m.itertuples()}
    floors = set(d[d.part == "floor"].dataset)
    ok = want <= have and floors >= set(CELLS)
    return ok, (f"G2 {'PASS' if ok else 'FAIL'}: {len(want & have)}/{len(want)} (cell, arm) rows; floors for "
                f"{len(floors & set(CELLS))}/{len(CELLS)} datasets; {int((d.part == 'long').sum())} long-sequence rows")


def _good(d: pd.DataFrame) -> pd.DataFrame:
    """mem rows that reproduce E110 (the control is not generated: always kept)."""
    m = d[d.part == "mem"]
    return m[(m.arm == "control") | (m.reproduced.fillna(0).astype(int) == 1)]


def p1(d: pd.DataFrame) -> tuple[bool, str]:
    g = _good(d)
    want = {(ds, s, n, a) for ds, (sizes, seeds) in CELLS.items() for n in sizes for s in seeds for a in KERNELS}
    k = g[g.arm.isin(KERNELS)]
    have = {(r.dataset, int(r.seed), int(r.n), r.arm) for r in k.itertuples()}
    copies = int((k.frac_mem > 0).sum())
    lg = d[(d.part == "long") & d.arm.isin(KERNELS)]
    long_copies = int((lg.frac_mem > 0).sum())
    ok = want <= have and copies == 0 and long_copies == 0 and len(lg) > 0
    return ok, (f"kernel/kernel_chain cells with any copy: {copies} of {len(k)} (missing {len(want - have)}); "
                f"long-sequence sets with any copy: {long_copies} of {len(lg)}")


def p2(d: pd.DataFrame) -> tuple[bool, str]:
    g = _good(d)
    ok, parts = True, []
    for ds, (sizes, _) in CELLS.items():
        for n in sizes:
            c = g[(g.dataset == ds) & (g.n == n)]
            ctrl = c[c.arm == "control"]
            if ctrl.empty:
                ok = False
                parts.append(f"{ds} n{n}: no control")
                continue
            base = float(np.average(ctrl.frac_mem, weights=ctrl.n_samples))
            for a in NETS:
                if ds == "alanine" and a == "window":
                    continue
                x = c[c.arm == a]
                if x.empty:
                    ok = False
                    parts.append(f"{ds} n{n} {a}: missing")
                    continue
                v = float(np.average(x.frac_mem, weights=x.n_samples))
                ok &= bool(v <= base + 0.02)
                if v > 0 or base > 0:
                    parts.append(f"{ds} n{n} {a} {v:.3f} (control {base:.3f})")
    return ok, "; ".join(parts) if parts else "every network and control: frac_mem 0"


def p3(d: pd.DataFrame) -> tuple[bool, str]:
    g = _good(d)
    med = g[g.arm.isin(GEN_ARMS)].groupby(["dataset", "n", "arm"]).med_ratio.median()
    low = med[med < 0.8]
    want = {(ds, n, a) for ds, (sizes, _) in CELLS.items() for n in sizes for a in arms_of(ds)}
    missing = want - set(med.index)
    ok = low.empty and not missing
    lo = ", ".join(f"{i[0]} n{i[1]} {i[2]} {v:.2f}" for i, v in low.items())
    return ok, (f"lowest median med_ratio {med.min():.3f}; below 0.8: {lo or 'none'}; missing {len(missing)}")


def main() -> int:
    d = _read("hpc_E114/e114.csv")
    if d is None:
        print("E114 output missing (outputs/hpc_E114/e114.csv)")
        return 1
    _, msg1, bad = g1(d)
    print(msg1)
    if len(bad):
        print(bad.to_string(index=False))
    print(g2(d)[1])
    for pid, fn in (("P1", p1), ("P2", p2), ("P3", p3)):
        ok, msg = fn(d)
        print(f"{pid} {'CONFIRMED' if ok else 'FALSIFIED'}: {msg}")
    g = _good(d)
    print("\nD1 (L 32): frac_mem / median med_ratio per (dataset, n, arm)")
    print(g.groupby(["dataset", "n", "arm"]).agg(frac_mem=("frac_mem", "mean"), med_ratio=("med_ratio", "median"),
                                                  q05_ratio=("q05_ratio", "median")).round(3).to_string())
    lg = d[d.part == "long"]
    if len(lg):
        print("\nD1 (long, seed 0): frac_mem / med_ratio")
        print(lg[["dataset", "n", "arm", "n_samples", "frac_mem", "med_ratio", "q05_ratio"]].round(4).to_string(
            index=False))
    fl = d[d.part == "floor"]
    if len(fl):
        print("\nD2 floors")
        print(fl[["dataset", "L", "arm", "n_a", "n_b", "pair_sw2", "acf_err", "acf_long_err"]].round(4).to_string(
            index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
