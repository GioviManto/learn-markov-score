#!/usr/bin/env python
"""Read E121 (E120's every-checkpoint nearest-neighbour divergence at the other sizes) exactly as registered.

Written on 16 Dec 2026 before any E121 output existed. Inputs: outputs/hpc_E121_{laplace,hairpin_k,hairpin_nets}/
*_dyn.csv; E120's n = 32 laplace curve (outputs/hpc_E120_dyn_laplace) for P1; E117's frozen rows for G1.

    PYTHONPATH=src python tools/core/read_e121.py     # prints G1, P1-P3, D2; writes outputs/E121_read/*.csv

G1: the selected and last mem rows equal E117's within 1e-6 absolute in f_mem, med_ratio and nn_kl in >= 90% of the
    (dataset, n, seed, arm) cells.
P1: laplace, mlp and transformer: the step of the lowest seed-median NN divergence is non-decreasing over
    n = 32, 128, 512, 2048 (n = 32 from E120).
P2: kernel, every (dataset, n): seed-median divergence at last <= 2 x that at selected + 0.05.
P3: at the largest n of each dataset, the kernel's seed-median divergence at selected is the lowest of the four arms
    or within 0.02 of it.
A missing cell counts against the prediction it belongs to.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "E121_read"
SIZES = {"laplace": (128, 512, 2048), "hairpin": (64, 256)}
ARMS = ("kernel", "window", "transformer", "mlp")
SEEDS = (0, 1, 2, 3)
KEY = ["dataset", "n", "seed", "arm"]
DIRS = {"hpc_E121_laplace": "laplace_dyn.csv", "hpc_E121_hairpin_k": "hairpin_dyn.csv",
        "hpc_E121_hairpin_nets": "hairpin_dyn.csv"}


def load(dirs: dict) -> pd.DataFrame:
    out = [pd.read_csv(ROOT / "outputs" / d / f, low_memory=False) for d, f in dirs.items()
           if (ROOT / "outputs" / d / f).exists()]
    if not out:
        raise SystemExit("no E121 outputs yet")
    return pd.concat(out, ignore_index=True)


def g1(d: pd.DataFrame) -> bool:
    old = pd.concat([pd.read_csv(ROOT / "outputs" / f"hpc_E117_{ds}" / f"{ds}.csv", low_memory=False)
                     for ds in SIZES], ignore_index=True)
    new = d[(d.kind == "mem") & d.which.isin(["selected", "last"])]
    j = new.merge(old[old.kind == "mem"], on=KEY + ["which"], suffixes=("", "_e117"))
    ok_cells, n_cells = 0, sum(len(v) for v in SIZES.values()) * len(SEEDS) * len(ARMS)
    for _, g in j.groupby(KEY):
        diffs = [abs(r[c] - r[c + "_e117"]) for _, r in g.iterrows() for c in ("f_mem", "med_ratio", "nn_kl")]
        ok_cells += int(len(g) == 2 and all(np.isfinite(x) and x <= 1e-6 for x in diffs))
    print(f"G1: {ok_cells}/{n_cells} cells reproduce E117 -> {'PASS' if ok_cells >= 0.9 * n_cells else 'FAIL'}")
    return ok_cells >= 0.9 * n_cells


def curves(d: pd.DataFrame) -> pd.DataFrame:
    """Seed-median NN divergence per (dataset, n, arm, step) over every checkpoint's generation (the selected and
    last checkpoints carry E117's tags, the others ck<step>; the perfect generator's rows are kind floor)."""
    m = d[(d.kind == "mem") & (d.failed != 1)].drop_duplicates(KEY + ["step"])
    c = m.groupby(["dataset", "n", "arm", "step"]).agg(nn_kl=("nn_kl", "median"), seeds=("seed", "nunique"))
    return c.reset_index()


def at(d: pd.DataFrame, which: str) -> pd.DataFrame:
    m = d[(d.kind == "mem") & (d.which == which)]
    return m.groupby(["dataset", "n", "arm"]).nn_kl.median()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = load(DIRS)
    d32 = load({"hpc_E120_dyn_laplace": "laplace_dyn.csv"})
    g1(d)
    c = curves(pd.concat([d, d32[d32.n == 32]], ignore_index=True))
    c.to_csv(OUT / "curves.csv", index=False)
    argmin = c.loc[c.groupby(["dataset", "n", "arm"]).nn_kl.idxmin()].set_index(["dataset", "n", "arm"]).step
    argmin.to_csv(OUT / "argmin_step.csv")
    print("D2: step of the lowest seed-median divergence\n", argmin.unstack("arm").to_string())

    ok1 = True
    for arm in ("mlp", "transformer"):
        steps = [argmin.get(("laplace", n, arm), np.nan) for n in (32, 128, 512, 2048)]
        mono = all(np.isfinite(steps)) and all(a <= b for a, b in zip(steps, steps[1:]))
        print(f"P1 {arm}: argmin steps {steps} -> {'non-decreasing' if mono else 'NOT'}")
        ok1 &= mono
    print("P1:", "CONFIRMED" if ok1 else "FALSIFIED")

    sel, last = at(d, "selected"), at(d, "last")
    ok2 = True
    for ds, ns in SIZES.items():
        for n in ns:
            s, l_ = sel.get((ds, n, "kernel"), np.nan), last.get((ds, n, "kernel"), np.nan)
            good = np.isfinite(s) and np.isfinite(l_) and l_ <= 2 * s + 0.05
            print(f"P2 {ds} n{n}: kernel selected {s:.3f} last {l_:.3f} -> {'ok' if good else 'no'}")
            ok2 &= bool(good)
    print("P2:", "CONFIRMED" if ok2 else "FALSIFIED")

    ok3 = True
    for ds, ns in SIZES.items():
        v = {a: sel.get((ds, max(ns), a), np.nan) for a in ARMS}
        good = all(np.isfinite(list(v.values()))) and v["kernel"] <= min(v.values()) + 0.02
        print(f"P3 {ds} n{max(ns)}: " + " ".join(f"{a} {x:.3f}" for a, x in v.items()) + f" -> {'ok' if good else 'no'}")
        ok3 &= bool(good)
    print("P3:", "CONFIRMED" if ok3 else "FALSIFIED")
    pd.DataFrame({"selected": sel, "last": last}).to_csv(OUT / "selected_last.csv")


if __name__ == "__main__":
    main()
