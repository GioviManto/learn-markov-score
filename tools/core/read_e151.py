#!/usr/bin/env python
"""E151 — the predeclared read (experiments/registry/E151.json): gates G1, G2, predictions P1-P3, D1.

Inputs (frozen): outputs/hpc_E151/copies.csv and outputs/hpc_E114/e114.csv. Exit status 1 if a gate fails.

    PYTHONPATH=src python tools/core/read_e151.py [--outputs DIR]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["dataset", "k", "seed", "n"]
CELLS = {("laplace", 0): ((32, 2048), 8), ("field", 0): ((32, 2048), 8), ("hairpin", 0): ((16, 256), 8), ("calcium", 7): ((16, 512), 4),
         ("alanine", 0): ((16, 4096), 4)}
NETS = ("transformer", "window", "mlp")


def expected() -> set:
    return {(ds, k, s, n, a) for (ds, k), (ns, seeds) in CELLS.items() for n in ns for s in range(seeds)
            for a in ((*NETS, "control") if ds != "alanine" else ("transformer", "control"))}


def gate_g1(c: pd.DataFrame, old: pd.DataFrame) -> tuple:
    a = c[c.arm == "control"].set_index(KEY)[["frac_mem", "med_ratio"]]
    b = old[(old.part == "mem") & (old.arm == "control")].set_index(KEY)[["frac_mem", "med_ratio"]]
    j = a.join(b, rsuffix="_old", how="inner")
    worst = max((j.frac_mem - j.frac_mem_old).abs().max(), (j.med_ratio - j.med_ratio_old).abs().max())
    return bool(len(j) == len(b) and worst <= 1e-9), f"{len(j)}/{len(b)} controls of E114, largest difference {worst:.1e}"


def gate_g2(c: pd.DataFrame) -> tuple:
    have = set(zip(c.dataset, c.k, c.seed, c.n, c.arm))
    ok = have == expected() and len(c) == len(have) and np.isfinite(c[["frac_mem", "med_ratio"]].to_numpy(float)).all()
    return bool(ok), f"{len(have & expected())}/{len(expected())} rows"


def table(c: pd.DataFrame) -> pd.DataFrame:
    return c.groupby(["dataset", "n", "arm"]).frac_mem.mean().unstack()


def verdicts(c: pd.DataFrame) -> dict:
    t = table(c)
    over = t.sub(t.control, axis=0)
    w = c[c.arm == "window"].frac_mem
    p1, p3 = float(over[["transformer", "window"]].max().max()), float(over.mlp.max())
    return {"P1 transformer and window CNN at most the control + 0.02 (largest excess)": (p1 <= .02, round(p1, 4)),
            "P2 window CNN: no copy in any cell (largest share)": (bool((w == 0).all()), float(w.max())),
            "P3 global MLP at most the control + 0.02 (largest excess)": (p3 <= .02, round(p3, 4))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", type=Path, default=Path(__file__).resolve().parents[2] / "outputs")
    O = ap.parse_args().outputs
    d = pd.read_csv(O / "hpc_E151/copies.csv", low_memory=False)
    c, old = d[d.kind == "copies"], pd.read_csv(O / "hpc_E114/e114.csv", low_memory=False)
    gates = {"G1 same data, tags and metric as E114": gate_g1(c, old), "G2 coverage": gate_g2(c)}
    for name, (ok, msg) in gates.items():
        print(f"{name}: {msg} -> {'PASS' if ok else 'FAIL'}")
    if not gates["G2 coverage"][0]:
        return 1
    for name, (ok, msg) in verdicts(c).items():
        print(f"{name}: {msg} -> {'CONFIRMED' if ok else 'FALSIFIED'}")
    e = old[old.part == "mem"]
    print("\nD1 share of copies, mean over seeds\n" + table(c).round(4).to_string())
    print("\nD1 the same, E114 (old networks; kernels)\n" + table(e).round(4).to_string())
    print("\nD1 distance to the training windows over distance to new windows, seed medians\n"
          + c.groupby(["dataset", "n", "arm"]).med_ratio.median().unstack().round(3).to_string())
    return 0 if all(ok for ok, _ in gates.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
