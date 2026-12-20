#!/usr/bin/env python
"""Read E130 (stalled clean fits; the sampler's first-site law) exactly as registered (E130.json).

Written on 20 Dec 2026 before any E130 output existed, and tested both ways (tests/test_e130_reader.py).

    python tools/core/read_e130.py [--root REPO]

Inputs (under --root):
    outputs/hpc_E130/clean_laplace.csv, clean_field.csv, mem_laplace.csv, mem_hairpin.csv, gen.csv
    the sources: outputs/hpc_E93_<ds>_d<d>[_n32768]/rows.csv, outputs/hpc_E120_dyn_laplace/laplace_dyn.csv,
    outputs/hpc_E120_dyn_hairpin_k/hairpin_dyn.csv, outputs/hpc_E126/e126.csv

Exit status: 1 if any gate fails on the parts present; 3 if every present gate passes but a part is missing; 0 if
every part is present and every gate passes. A missing cell counts against the prediction it belongs to.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DS93, NS93 = (16, 32, 64, 128), (32, 128, 512, 2048, 8192)
CELLS93 = [(ds, d, n) for ds in ("laplace", "field") for d in DS93 for n in NS93] + \
          [(ds, 32, 32768) for ds in ("laplace", "field")]
STALLED = {("field", 16, 8192, 3), ("field", 32, 2048, 4), ("field", 32, 8192, 0), ("field", 64, 32, 7),
           ("field", 64, 128, 6), ("field", 64, 512, 0), ("field", 64, 8192, 2), ("field", 128, 128, 3),
           ("field", 128, 2048, 6), ("field", 128, 8192, 3), ("field", 128, 8192, 7), ("laplace", 32, 512, 0),
           ("laplace", 32, 512, 5)}
CAP = 800


def rel(a, b) -> float:
    a, b = float(a), float(b)
    if np.isnan(a) and np.isnan(b):
        return 0.0
    return abs(a - b) / max(abs(b), 1e-300)


def verdict(ok: bool) -> str:
    return "CONFIRMED" if ok else "FALSIFIED"


def load_e93(root: Path) -> pd.DataFrame:
    fs = sorted((root / "outputs").glob("hpc_E93_*_d*/rows.csv"))
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    return d[d.failed == 0]


def clean(root: Path) -> tuple[bool, bool]:
    fs = [root / "outputs" / "hpc_E130" / f"clean_{ds}.csv" for ds in ("laplace", "field")]
    have = [f for f in fs if f.exists()]
    if not have:
        print("CLEAN: no output yet")
        return True, False
    new = pd.concat([pd.read_csv(f) for f in have], ignore_index=True)
    old = load_e93(root)
    o = old[old.arm == "kernel_clean"].set_index(["dataset", "d", "n", "seed"])
    med_old = o.excess.groupby(["dataset", "d", "n"]).median()
    rule = {k for k, r in o.iterrows() if r.excess > 5 * med_old[k[:3]] and r.checkpoint < CAP}
    print(f"stalled list: E93's rule finds {len(rule)} cells; matches the registered 13: {rule == STALLED}")

    chk = new[new.arm == "kernel_clean_e93"].set_index(["dataset", "d", "n", "seed"])
    ok1 = [k in chk.index and int(chk.loc[k].checkpoint) == int(o.loc[k].checkpoint)
           and rel(chk.loc[k].excess, o.loc[k].excess) <= 1e-6 for k in STALLED]
    g1 = sum(ok1) >= 12
    print(f"G1: {sum(ok1)}/13 old-setting rows reproduce E93 -> {'PASS' if g1 else 'FAIL'}")

    nk = new[(new.arm == "kernel_clean") & (new.failed == 0)].set_index(["dataset", "d", "n", "seed"])
    z = nk[nk.n_retry == 0]
    ok2 = [k in o.index and int(r.checkpoint) == int(o.loc[k].checkpoint) and rel(r.excess, o.loc[k].excess) <= 1e-6
           for k, r in z.iterrows()]
    g2 = all(ok2)
    print(f"G2: {sum(ok2)}/{len(ok2)} rows without a retried M-step equal E93's"
          f"{' (vacuous: no such row)' if not ok2 else ''} -> {'PASS' if g2 else 'FAIL'}")
    print(f"    rows: {len(nk)} of 336; with a retry {int((nk.n_retry > 0).sum())}, with a fully rejected M-step "
          f"{int((nk.n_reject > 0).sum())}; smallest lr {nk.lr_min.min():.1e}")

    med_new = nk.excess.groupby(["dataset", "d", "n"]).median()
    p1 = [(k, float(nk.excess.get(k, np.nan)), float(med_old[k[:3]])) for k in sorted(STALLED)]
    ok_p1 = all(np.isfinite(v) and v <= 3 * m for _, v, m in p1)
    print(f"P1: stalled cells now {sum(np.isfinite(v) and v <= 3 * m for _, v, m in p1)}/13 within 3x E93's median "
          f"-> {verdict(ok_p1)}")
    for k, v, m in p1:
        print(f"    {k}: {o.loc[k].excess:.3g} -> {v:.3g} (E93 median {m:.3g})")
    left = [k for k, r in nk.iterrows() if r.excess > 5 * med_new[k[:3]] and r.checkpoint < CAP]
    print(f"P2: rows still stalled: {left} -> {verdict(not left and len(nk) == 336)}")
    ch = {c: rel(med_new.get(c, np.nan), med_old[c]) for c in CELLS93}
    n_ok = sum(np.isfinite(v) and v < 0.10 for v in ch.values())
    print(f"P3: {n_ok}/42 cells move their seed median by less than 10% -> {verdict(n_ok >= 38)}")
    for c, v in ch.items():
        if not (np.isfinite(v) and v < 0.10):
            print(f"    {c}: {med_old[c]:.3g} -> {med_new.get(c, np.nan):.3g}")
    em = old[old.arm == "kernel_em"].groupby(["dataset", "d", "n"]).excess.median()
    p4 = {}
    for ds in ("laplace", "field"):
        c = (ds, 32, 2048)
        r_old, r_new = em[c] / med_old[c], em[c] / med_new.get(c, np.nan)
        p4[ds] = (r_old, r_new, rel(r_new, r_old) < 0.10)
    print("P4: EM/ML gap at d = 32, n = 2048: " + ", ".join(f"{ds} {a:.2f} -> {b:.2f}" for ds, (a, b, _) in p4.items())
          + f" -> {verdict(all(v[2] for v in p4.values()))}")
    return g1 and g2, len(have) == 2


def mem(root: Path) -> tuple[bool, bool]:
    src = {"laplace": root / "outputs/hpc_E120_dyn_laplace/laplace_dyn.csv",
           "hairpin": root / "outputs/hpc_E120_dyn_hairpin_k/hairpin_dyn.csv"}
    fs = {ds: root / "outputs" / "hpc_E130" / f"mem_{ds}.csv" for ds in src}
    have = {ds: f for ds, f in fs.items() if f.exists()}
    if not have:
        print("MEM: no output yet")
        return True, False
    new = pd.concat([pd.read_csv(f, low_memory=False) for f in have.values()], ignore_index=True)
    old = pd.concat([pd.read_csv(src[ds], low_memory=False) for ds in have], ignore_index=True)
    old = old[old.arm == "kernel"]
    cells_ok, floors_ok = 0, 0
    for (ds, n, s), x in new[new.kind == "curve"].groupby(["dataset", "n", "seed"]):
        y = old[(old.kind == "curve") & (old.dataset == ds) & (old.n == n) & (old.seed == s)]
        j = x.merge(y, on="step", suffixes=("", "_o"))
        same = len(j) == len(x) == len(y) and all(rel(r[c], r[c + "_o"]) <= 1e-9 for _, r in j.iterrows()
                                                  for c in ("train_dsm", "test_dsm", "val"))
        f, g = new[(new.kind == "fit") & (new.dataset == ds) & (new.seed == s)], old[(old.kind == "fit") & (old.dataset == ds) & (old.seed == s)]
        same = same and len(f) == len(g) == 1 and float(f.selected.iloc[0]) == float(g.selected.iloc[0]) \
            and float(f["last"].iloc[0]) == float(g["last"].iloc[0])
        cells_ok += bool(same)
    fl = new[new.kind == "floor"].merge(old[old.kind == "floor"], on=["dataset", "n", "seed", "which"], suffixes=("", "_o"))
    floors_ok = sum(rel(r.nn_kl, r.nn_kl_o) <= 1e-9 for _, r in fl.iterrows())
    want_cells, want_floor = 4 * len(have), (16 if "laplace" in have else 0)
    g3 = cells_ok == want_cells and floors_ok == want_floor
    print(f"G3: {cells_ok}/{want_cells} cells reproduce E120's curve and fit rows; {floors_ok}/{want_floor} floor rows"
          f" -> {'PASS' if g3 else 'FAIL'}")

    m = new[(new.kind == "mem") & (new.failed != 1)]
    targets = [("laplace", 2, "last"), ("hairpin", 1, "selected")]
    vals = {t: m[(m.dataset == t[0]) & (m.seed == t[1]) & (m.which == t[2])].nn_kl for t in targets}
    vals = {t: float(v.iloc[0]) if len(v) else np.nan for t, v in vals.items()}
    print(f"P5: {', '.join(f'{t[0]} seed {t[1]} {t[2]} nn_kl {v:.3f}' for t, v in vals.items())} -> "
          f"{verdict(all(np.isfinite(v) and v <= 0.3 for v in vals.values()) and len(have) == 2)}")
    worst = float(m.edge_frac.max()) if len(m) else np.nan
    print(f"P6: largest fraction of windows past |x| = 6 at any checkpoint {worst:.4f} -> "
          f"{verdict(np.isfinite(worst) and worst <= 1 / 256 + 1e-12 and len(have) == 2)}")
    p7 = {}
    for ds in ("laplace", "hairpin"):
        x = m[m.dataset == ds]
        p7[ds] = (float(x[x.which == "selected"].nn_kl.median()), float(x[x.which == "last"].nn_kl.median()))
    print("P7: seed-median nn_kl selected -> last: " + ", ".join(f"{ds} {a:.3f} -> {b:.3f}" for ds, (a, b) in p7.items())
          + f" -> {verdict(all(np.isfinite(b) and b <= 2 * a for a, b in p7.values()))}")
    return g3, len(have) == 2


def gen(root: Path) -> tuple[bool, bool]:
    f = root / "outputs" / "hpc_E130" / "gen.csv"
    if not f.exists():
        print("GEN: no output yet")
        return True, False
    new = pd.read_csv(f, low_memory=False)
    new = new[new.kind == "gen"]
    old = pd.read_csv(root / "outputs" / "hpc_E126" / "e126.csv", low_memory=False)
    old = old[(old.kind == "gen") & old.arm.isin(["kernel", "kernel_chain"])]
    j = new.merge(old, on=["dataset", "k", "seed", "n", "arm"], suffixes=("", "_o"))
    fld = j[j.dataset == "field"]
    n_fld = sum(rel(r.var_gen, r.var_gen_o) <= 1e-9 and rel(r.acf1_gen, r.acf1_gen_o) <= 1e-9 for _, r in fld.iterrows())
    ref = all(rel(r.var_ref, r.var_ref_o) <= 1e-9 and rel(r.acf1_ref, r.acf1_ref_o) <= 1e-9 for _, r in j.iterrows())
    g4 = n_fld == 16 and ref and len(j) == len(new) == 56
    print(f"G4: field {n_fld}/16 rows reproduce E126; references equal E126's in every cell: {ref}; "
          f"{len(j)}/56 rows -> {'PASS' if g4 else 'FAIL'}")

    ca = new[new.dataset == "calcium"]
    print(f"P8: calcium sequences past |x| = 12, largest fraction {ca.edge_frac.max():.3f} -> "
          f"{verdict(len(ca) == 8 and float(ca.edge_frac.max()) <= 1 / 64 + 1e-12)}")
    k1 = ca[(ca.seed == 1) & (ca.arm == "kernel")]
    c1 = ca[(ca.seed == 1) & (ca.arm == "kernel_chain")]
    rv = float(k1.var_gen.iloc[0] / k1.var_ref.iloc[0]) if len(k1) else np.nan
    da = float(abs(c1.acf1_gen.iloc[0] - c1.acf1_ref.iloc[0])) if len(c1) else np.nan
    print(f"P9: calcium seed 1: kernel var ratio {rv:.2f}, chain |acf1 gap| {da:.3f} -> "
          f"{verdict(np.isfinite(rv) and 1 / 1.5 <= rv <= 1.5 and np.isfinite(da) and da <= 0.1)}")
    ok10 = []
    for ds in ("laplace", "hairpin"):
        for arm in ("kernel", "kernel_chain"):
            x = j[(j.dataset == ds) & (j.arm == arm)]
            for c in ("var_gen", "acf1_gen"):
                a, b = float(x[c].median()), float(x[c + "_o"].median())
                ok10.append(len(x) == 8 and rel(a, b) < 0.05)
                print(f"    {ds} {arm} {c}: {b:.4f} -> {a:.4f}")
    print(f"P10: {sum(ok10)}/8 seed medians within 5% of E126 -> {verdict(all(ok10))}")
    return g4, True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    root = ap.parse_args().root
    gates, complete = [], []
    for part in (clean, mem, gen):
        g, c = part(root)
        gates.append(g)
        complete.append(c)
    if not all(gates):
        print("E130: a gate FAILED")
        return 1
    if not all(complete):
        print("E130: gates pass on the parts present; some part is missing")
        return 3
    print("E130: every gate passes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
