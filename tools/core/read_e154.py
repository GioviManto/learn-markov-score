#!/usr/bin/env python
"""E154: the kernel's curves and samples with E152's and E153's kernels, against the frozen ones. Gates G1-G3, predictions
P1-P6, then D1-D2. Written before any E154 output existed. Exit 0 if every gate passes, 1 if one fails, 2 if files are missing.

    python tools/core/read_e154.py [--new outputs/hpc_E154] [--old outputs]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BIG = {"laplace": 2048, "field": 2048, "hairpin": 256, "calcium": 512, "alanine": 4096}
SMALL = {"laplace": 32, "field": 32, "hairpin": 16, "calcium": 16, "alanine": 16}
SEEDS = {"laplace": 8, "field": 8, "hairpin": 8, "calcium": 4, "alanine": 4}
LENGTHS, TASKS = (32, 128, 512, 2048), ("impute", "forecast", "forecast_long")
PARTS = ("check", "dsm", "gen", "cond")
KEY = ["dataset", "n", "seed"]


def old_tables(old: Path) -> dict:
    """The frozen kernel rows of E110 (loss), E130 (generation; alanine: E126) and E112 (gaps and forecasts)."""
    def cat(pat, name):
        return pd.concat([pd.read_csv(f, low_memory=False) for f in sorted(old.glob(f"{pat}/{name}"))])
    a, b, c = cat("hpc_E110_*", "e110.csv"), cat("hpc_E126", "e126.csv"), cat("hpc_E112_*", "e112.csv")
    b = pd.concat([b[b.dataset == "alanine"], cat("hpc_E130", "gen.csv")])
    return dict(dsm=a[(a.kind == "dsm") & (a.arm == "kernel")], gen=b[(b.kind == "gen") & b.arm.isin(("kernel", "kernel_chain"))],
                cond=c[(c.kind == "cond") & c.arm.isin(("kernel_cond", "kernel_exact"))])


def expected(part) -> set:
    out = set()
    for ds in BIG:
        for s in range(SEEDS[ds]):
            if part == "dsm":
                out |= {(ds, n, s, "kernel", "", L) for n in (SMALL[ds], BIG[ds]) for L in LENGTHS}
            elif part == "gen":
                out |= {(ds, BIG[ds], s, a, "", 512) for a in ("kernel", "kernel_chain")}
            elif part == "cond" and ds != "alanine":
                out |= {(ds, BIG[ds], s, a, t, 128 if t == "forecast_long" else 32) for a in ("kernel_cond", "kernel_exact") for t in TASKS}
    if part == "check":
        out |= {(ds, BIG[ds], 0, "kernel", "", L) for ds in BIG for L in (32, 128, 512)}
        out |= {("hairpin", 256, 0, "kernel_cond", t, 32) for t in ("impute", "forecast")}
    return out


def present(d) -> set:
    t = d.task.fillna("") if "task" in d else pd.Series("", index=d.index)
    return set(zip(d.dataset, d.n, d.seed, d.arm, t, d.L))


def near(a, b) -> float:
    return abs(a / b - 1)


def gate_g1(chk, old) -> tuple[bool, list]:
    """(pass, lines): every number of the old kernels against its frozen row."""
    lines, ok = [], True
    for r in chk.itertuples():
        o = old[r.kind]
        o = o[(o.dataset == r.dataset) & (o.n == r.n) & (o.seed == 0) & (o.arm == r.arm) & (o.L == r.L)]
        if r.kind == "cond":
            o = o[o.task == r.task]
        if len(o) != 1:
            return False, lines + [f"   no frozen row for {(r.kind, r.dataset, r.L)}"]
        o, tol = o.iloc[0], 1e-3 if r.dataset == "alanine" else 1e-6
        for c in {"dsm": ("dsm",), "gen": ("var_gen", "acf1_gen"), "cond": ("crps",)}[r.kind]:
            q = near(getattr(r, c), o[c])
            ok &= q <= tol
            lines.append(f"   {r.kind:4s} {r.dataset:8s} L {int(r.L):4d} {c:8s} {q:.1e}{'' if q <= tol else '  FAIL'}")
    return bool(ok), lines


def gate_g2(dsm) -> float:
    q = dsm[dsm.L == 32]
    return float((q.dsm / q.source_loss - 1).abs().max())


def gate_g3(t) -> list:
    bad = []
    for p in PARTS:
        bad += [f"missing {p} {x}" for x in sorted(expected(p) - present(t[p]))]
        for kind, c in (("dsm", "dsm"), ("gen", "var_gen"), ("cond", "crps")):
            q = t[p][t[p].kind == kind]
            bad += [f"not finite {p} {tuple(x)}" for x in q[~np.isfinite(q[c].astype(float))][KEY].to_numpy()] if len(q) else []
    return bad


def change(new, old, col, by) -> pd.Series:
    """Per cent change of the seed median, new against old, over the same seeds."""
    a = new.groupby(by)[col].median()
    b = old.merge(new[by + ["seed"]].drop_duplicates(), on=by + ["seed"]).groupby(by)[col].median()
    return 100 * (a / b - 1)


def big(d) -> pd.DataFrame:
    return d[d.n == d.dataset.map(BIG)]


def p1(t, old):
    a = big(t["dsm"])
    m = a[a.dataset == "alanine"].merge(old["dsm"], on=KEY + ["L"], suffixes=("", "_old"))
    w = (m.dsm < m.dsm_old).groupby(m.L).sum()
    return bool((w == 4).all() and len(w) == 4), f"seeds with a lower loss at each length: {w.to_dict()}"


def p2(t):
    g = t["gen"][t["gen"].dataset == "alanine"].groupby("arm").rare.mean()
    return bool(g.between(.01, .06).all() and len(g) == 2), f"share with phi > 0: {(100 * g).round(2).to_dict()} per cent"


def p3(t, old):
    c = change(big(t["dsm"]), old["dsm"], "dsm", ["dataset", "n", "L"]).drop("alanine")
    return bool((c.abs() < .5).all() and len(c) == 16), f"largest change of the median {c.abs().max():.3f} per cent at {c.abs().idxmax()}"


def p4(t):
    m = big(t["dsm"]).groupby(["dataset", "L"]).dsm.median().unstack()
    q = m[2048] / m[32]
    return bool((q <= 1.01).all() and len(q) == 5), f"2,048 sites over 32: {q.round(4).to_dict()}"


def p5(t, old):
    a = t["cond"][t["cond"].arm == "kernel_cond"]
    c = change(a, old["cond"][old["cond"].arm == "kernel_cond"], "crps", ["dataset", "n", "task"])
    return bool((c.abs() < 1).all() and len(c) == 12), f"largest change of the median CRPS {c.abs().max():.3f} per cent at {c.abs().idxmax()}"


def p6(t):
    v = t["gen"][(t["gen"].dataset == "hairpin") & (t["gen"].arm == "kernel")].dwell_ratio.median()
    return bool(.9 <= v <= 1.1), f"dwell time over the data's: {v:.3f}"


def table(new, old, col, by, title):
    def q(d, tag):
        return d.groupby(by)[col].quantile([.25, .5, .75]).unstack().set_axis([f"{tag} 25", tag, f"{tag} 75"], axis=1)
    o = old.merge(new[by + ["seed"]].drop_duplicates(), on=by + ["seed"])
    print(f"\n{title}")
    print(q(new, "new").join(q(o, "old")).round(5).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default=str(ROOT / "outputs/hpc_E154"))
    ap.add_argument("--old", default=str(ROOT / "outputs"))
    a = ap.parse_args()
    miss = [p for p in PARTS if not (Path(a.new) / f"{p}.csv").exists()]
    if miss:
        print("missing:", miss)
        sys.exit(2)
    t, old = {p: pd.read_csv(Path(a.new) / f"{p}.csv", low_memory=False) for p in PARTS}, old_tables(Path(a.old))
    ok1, lines = gate_g1(t["check"], old)
    print("\n".join(lines))
    g2, g3 = gate_g2(t["dsm"]), gate_g3(t)
    gates = {"G1": (ok1, "the old kernels give the frozen numbers"), "G2": (g2 <= 1e-4, f"32 sites against E152 and E153: largest difference {g2:.1e}"),
             "G3": (not g3, "complete and finite" if not g3 else "; ".join(g3[:8]))}
    for k, (ok, s) in gates.items():
        print(f"{k} {'PASS' if ok else 'FAIL'}  {s}")
    for k, (ok, s) in {"P1": p1(t, old), "P2": p2(t), "P3": p3(t, old), "P4": p4(t), "P5": p5(t, old), "P6": p6(t)}.items():
        print(f"{k} {'CONFIRMED' if ok else 'FALSIFIED'}  {s}")
    table(t["dsm"], old["dsm"], "dsm", ["dataset", "n", "L"], "D1 loss at every length")
    for c in ("var_gen", "acf1_gen", "dwell_ratio", "acf_long_err"):
        table(t["gen"], old["gen"], c, ["dataset", "n", "arm"], f"D1 generation, {c}")
    for c in ("crps", "coverage"):
        table(t["cond"], old["cond"], c, ["dataset", "n", "task", "arm"], f"D1 gaps and forecasts, {c}")
    m = t["cond"].pivot_table(index=["dataset", "task", "seed"], columns="arm", values="crps")
    print("\nD2 CRPS, diffusion over exact sampling (median over seeds)")
    print((m.kernel_cond / m.kernel_exact).groupby(["dataset", "task"]).median().unstack().round(4).to_string())
    sys.exit(0 if all(ok for ok, _ in gates.values()) else 1)


if __name__ == "__main__":
    main()
