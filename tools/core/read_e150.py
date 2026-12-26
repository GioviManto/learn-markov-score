#!/usr/bin/env python
"""E150 — the predeclared read (experiments/registry/E150.json): gates G1, G2, predictions P1-P4, D1.

Inputs (frozen): outputs/hpc_E150/{memo.csv,gen/} and outputs/hpc_E146_memo/memo.csv. Writes outputs/E150_read/dyn.csv,
one row per cell and checkpoint, with the pull against 24 unseen sets. Exit status 1 if a gate fails.

    PYTHONPATH=src MSD_HAIRPIN_DIR=... python tools/core/read_e150.py [--outputs DIR]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nn_control as nc  # noqa: E402

CELLS, NETS, SEEDS = {"laplace": 32, "hairpin": 16}, ("transformer", "window", "mlp"), (0, 1, 2, 3)


def gate_g1(d: pd.DataFrame) -> tuple:
    have = {(r.dataset, int(r.n), int(r.seed), r.arm) for r in d[d.kind == "fit"].itertuples()}
    want = {(ds, n, s, a) for ds, n in CELLS.items() for s in SEEDS for a in NETS}
    ok = have == want and not d.failed.fillna(0).astype(bool).any()
    cur, mem = d[d.kind == "curve"], d[d.kind == "mem"]
    ok &= bool(np.isfinite(cur[["train_dsm", "test_dsm", "val"]].to_numpy(float)).all() and np.isfinite(mem.nn_kl.astype(float)).all())
    steps = lambda x: {k: set(v.step.astype(int)) for k, v in x.groupby(["dataset", "seed", "arm"])}  # noqa: E731
    ok &= steps(cur) == steps(mem)
    return bool(ok), f"{len(have & want)}/{len(want)} cells, {len(mem)} generated sets"


def medians(d: pd.DataFrame) -> pd.DataFrame:
    """Seed medians of the test loss and of the divergence at the selected and the last checkpoint."""
    k = ["dataset", "n", "seed", "arm"]
    m = d[(d.kind == "mem") & d.which.isin(["selected", "last"])][[*k, "step", "which", "nn_kl"]]
    fit = d[d.kind == "fit"][[*k, "selected", "last"]]
    same = fit[fit.selected == fit["last"]][k].merge(m[m.which == "selected"], on=k).assign(which="last")
    m = pd.concat([m, same]).drop_duplicates([*k, "which"])                          # one generation if selected == last
    m = m.merge(d[d.kind == "curve"][[*k, "step", "test_dsm"]], on=[*k, "step"])
    return m.groupby(["dataset", "n", "arm", "which"])[["test_dsm", "nn_kl"]].median()


def gate_g2(d: pd.DataFrame, e146: pd.DataFrame) -> tuple:
    a = medians(d)
    b = medians(e146[e146.weights == "averaged"]).reindex(a.index)
    dsm = (a.test_dsm / b.test_dsm - 1).abs()
    r = np.maximum(a.nn_kl / b.nn_kl, b.nn_kl / a.nn_kl)
    close = (r <= 1.5) | ((a.nn_kl - b.nn_kl).abs() <= 0.1)
    return bool((dsm <= 0.05).all() and close.all()), f"largest change of the test loss {dsm.max():.2%}; divergence outside the tolerance in {int((~close).sum())} of {len(a)}"


def verdicts(d: pd.DataFrame) -> dict:
    m = d[d.kind == "mem"]
    k = m.groupby(["dataset", "arm", "step"]).nn_kl.median()
    top = m.step.max()
    last = m[m.step == top].groupby(["dataset", "arm", "seed"]).nn_kl.last()
    med = last.groupby(level=["dataset", "arm"]).median()
    sel = m[m.which == "selected"].groupby(["dataset", "arm"]).nn_kl.median()
    p1 = {f"{ds} {a}": round(float(med[ds, a]), 2) for ds in CELLS for a in ("transformer", "mlp")}
    p2 = {ds: int(sum(last[ds, "window", s] < min(last[ds, "transformer", s], last[ds, "mlp", s]) for s in SEEDS)) for ds in CELLS}
    p3 = {ds: round(float(sel[ds, "transformer"]), 2) for ds in CELLS}
    p4 = {ds: round(float(k[ds, "mlp"].min()), 2) for ds in CELLS}
    return {"P1 long training: transformer and MLP above 1": (min(p1.values()) > 1, p1),
            "P2 long training: window CNN lowest, seeds of 4": (min(p2.values()) == 4, p2),
            "P3 selected checkpoint: transformer below 0.25": (max(p3.values()) < 0.25, p3),
            "P4 MLP above 0.5 at every checkpoint (minimum)": (min(p4.values()) > 0.5, p4)}


def dynamics(d: pd.DataFrame, folder: Path) -> pd.DataFrame:
    """Every generated set against its training windows and against windows no model saw."""
    rows = []
    for (ds, n, s), g in d[d.kind == "mem"].groupby(["dataset", "n", "seed"]):
        data = nc.cell_data(ds, int(n), int(s))
        for arm, h in g.groupby("arm"):
            z = np.load(folder / f"{ds}_n{n}_s{s}_{arm}.npz")
            for r in h.itertuples():
                G = z["last" if r.which == "last" and "last" in z.files else f"ck{int(r.step)}"]
                c = nc.score(G, nc.e117.nn_two(G.astype(float), data["A"])[0], data)
                assert abs(c["nn_train"] - r.nn_kl) < 0.05, (ds, s, arm, r.step, c["nn_train"], r.nn_kl)
                rows.append(dict(dataset=ds, n=n, seed=s, arm=arm, step=int(r.step), which=r.which, nn_kl=r.nn_kl,
                                 f_mem=r.f_mem, nn_fresh=c["nn_fresh"], pull=c["pull"], sd=c["sd"]))
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", type=Path, default=nc.ROOT / "outputs")
    O = ap.parse_args().outputs
    d = pd.read_csv(O / "hpc_E150/memo.csv", low_memory=False)
    e146 = pd.read_csv(O / "hpc_E146_memo/memo.csv", low_memory=False)
    e146 = e146[[CELLS.get(ds) == n for ds, n in zip(e146.dataset, e146.n)]]
    gates = {"G1 coverage": gate_g1(d), "G2 same runs as E146": gate_g2(d, e146)}
    for name, (ok, msg) in gates.items():
        print(f"{name}: {msg} -> {'PASS' if ok else 'FAIL'}")
    if not gates["G1 coverage"][0]:
        return 1
    for name, (ok, msg) in verdicts(d).items():
        print(f"{name}: {msg} -> {'CONFIRMED' if ok else 'FALSIFIED'}")
    y = dynamics(d, O / "hpc_E150/gen")
    (O / "E150_read").mkdir(exist_ok=True)
    y.to_csv(O / "E150_read/dyn.csv", index=False)
    print("\nD1 seed medians per checkpoint\n"
          + y.groupby(["dataset", "arm", "step"])[["nn_kl", "nn_fresh", "pull", "f_mem", "sd"]].median().round(3).to_string())
    return 0 if all(ok for ok, _ in gates.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
