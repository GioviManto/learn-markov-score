#!/usr/bin/env python
"""Read E124 (first-site law when sampling from long-trained laplace kernels) exactly as registered (E124.json).

Written on 16 Dec 2026 before any E124 output existed. Inputs: outputs/hpc_E124/laplace.csv; E117's frozen rows for G1.

    python tools/core/read_e124.py

G1: the stationary rows equal E117's mem rows (nn_kl, f_mem, med_ratio within 1e-6) in >= 15 of 16 cells.
P1: stationary mass on |x| > 6 > 0.5 for seed 2 at the last checkpoint at n = 32 and n = 128; < 0.01 at every selected.
P2: law normal: no window with max |x| > 6 in any cell; seed-median nn_kl at last <= 0.3 at n = 32 and at n = 128.
P3: law empirical: the same as P2.
G2 (hairpin): stationary rows equal E117's selected rows in >= 7 of 8 cells.
P4 (hairpin): stationary edge mass > 0.5 for seed 1 at n = 16; from N(0, 1) no window with max |x| > 6 in any cell.
A missing cell counts against the prediction it belongs to.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SIZES, SEEDS = (32, 128), (0, 1, 2, 3)
KEY = ["dataset", "n", "seed", "arm", "which"]


def main() -> None:
    d = pd.read_csv(ROOT / "outputs" / "hpc_E124" / "laplace.csv")
    m = d[(d.kind == "mem") & (d.failed != 1)]
    old = pd.read_csv(ROOT / "outputs" / "hpc_E117_laplace" / "laplace.csv")
    j = m[m.law == "stationary"].merge(old[(old.kind == "mem") & (old.arm == "kernel")], on=KEY, suffixes=("", "_e117"))
    ok = [all(abs(r[c] - r[c + "_e117"]) <= 1e-6 for c in ("nn_kl", "f_mem", "med_ratio")) for _, r in j.iterrows()]
    g1 = sum(ok) >= 15
    print(f"G1: {sum(ok)}/16 stationary cells reproduce E117 -> {'PASS' if g1 else 'FAIL'}")

    st = m[m.law == "stationary"].set_index(["n", "seed", "which"]).stat_edge_mass
    p1a = all(st.get((n, 2, "last"), np.nan) > 0.5 for n in SIZES)
    sel = [st.get((n, s, "selected"), np.nan) for n in SIZES for s in SEEDS]
    p1b = all(np.isfinite(sel)) and max(sel) < 0.01
    print(f"P1: seed 2 last edge mass {[round(float(st.get((n, 2, 'last'), np.nan)), 3) for n in SIZES]}, "
          f"max at selected {np.nanmax(sel):.2e} -> {'CONFIRMED' if p1a and p1b else 'FALSIFIED'}")

    for p, law in (("P2", "normal"), ("P3", "empirical")):
        x = m[m.law == law]
        cells = len(x) == len(SIZES) * len(SEEDS) * 2
        edge = float(x.edge_frac.max()) if len(x) else np.nan
        med = {n: float(x[(x.n == n) & (x.which == "last")].nn_kl.median()) for n in SIZES}
        good = cells and edge == 0.0 and all(np.isfinite(v) and v <= 0.3 for v in med.values())
        print(f"{p} ({law}): {len(x)} rows, max edge fraction {edge:.3f}, last seed-median nn_kl "
              f"{ {n: round(v, 3) for n, v in med.items()} } -> {'CONFIRMED' if good else 'FALSIFIED'}")
    hp = ROOT / "outputs" / "hpc_E124_hairpin" / "hairpin.csv"
    if hp.exists():
        h = pd.read_csv(hp)
        h = h[(h.kind == "mem") & (h.failed != 1)]
        oh = pd.read_csv(ROOT / "outputs" / "hpc_E117_hairpin" / "hairpin.csv")
        jh = h[h.law == "stationary"].merge(oh[(oh.kind == "mem") & (oh.arm == "kernel")], on=KEY, suffixes=("", "_e117"))
        okh = [all(abs(r[c] - r[c + "_e117"]) <= 1e-6 for c in ("nn_kl", "f_mem", "med_ratio")) for _, r in jh.iterrows()]
        print(f"G2 (hairpin): {sum(okh)}/8 stationary cells reproduce E117 -> {'PASS' if sum(okh) >= 7 else 'FAIL'}")
        sh = h[h.law == "stationary"].set_index(["n", "seed"]).stat_edge_mass
        nh = h[h.law == "normal"]
        p4 = sh.get((16, 1), np.nan) > 0.5 and len(nh) == 8 and float(nh.edge_frac.max()) == 0.0
        print(f"P4 (hairpin): seed 1 n16 edge mass {sh.get((16, 1), np.nan):.3f}; normal: {len(nh)} cells, max edge "
              f"fraction {nh.edge_frac.max() if len(nh) else np.nan:.3f} -> {'CONFIRMED' if p4 else 'FALSIFIED'}")
        th = h.assign(v=h.nn_kl.round(2).astype(str) + " (" + h.edge_frac.round(2).astype(str) + ")")
        print(th.pivot_table(index=["n", "seed"], columns="law", values="v", aggfunc="first").to_string())
    print("\nper cell nn_kl (edge fraction)")
    t = m.assign(v=m.nn_kl.round(2).astype(str) + " (" + m.edge_frac.round(2).astype(str) + ")")
    print(t.pivot_table(index=["n", "which", "seed"], columns="law", values="v", aggfunc="first").to_string())


if __name__ == "__main__":
    main()
