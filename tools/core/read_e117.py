#!/usr/bin/env python
"""Read E117 (memorization over training time) exactly as registered (E117.json).

Written on 13 Dec 2026 before any E117 output existed. Inputs: outputs/hpc_E117_*/{laplace,hairpin}.csv, and for G1 the
frozen sources (outputs/hpc_E93_laplace_d32/rows.csv, outputs/hpc_E98_kern/kernels.csv, outputs/hpc_E98_nets/nets.csv).
G2 is the unit test tests/test_e117_metrics.py.

    PYTHONPATH=src python tools/core/read_e117.py     # prints G1, P1-P7, D2-D3; writes outputs/E117_read/*.csv

A missing or failed task counts against every prediction that needs it. The onset of a task: the first checkpoint whose
relative gap (test - train) / test exceeds 5% (never: infinity).
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "E117_read"
DATASETS = ("laplace", "hairpin")
SIZES = {"laplace": (32, 128, 512, 2048), "hairpin": (16, 64, 256)}
SEEDS = (0, 1, 2, 3)
NETS = ("mlp", "window", "transformer")
ARMS = NETS + ("kernel",)
GAP = 0.05
LAST_STEP = 128000


def load() -> pd.DataFrame:
    fs = sorted(glob.glob(str(ROOT / "outputs" / "hpc_E117_*" / "*.csv")))
    if not fs:
        raise SystemExit("no outputs/hpc_E117_*/*.csv yet")
    d = pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True)
    d["failed"] = d["failed"].fillna(0)
    return d


def curve(d, ds, n, s, arm) -> pd.DataFrame:
    return d[(d.kind == "curve") & (d.dataset == ds) & (d.n == n) & (d.seed == s) & (d.arm == arm)].sort_values("step")


def onset(d, ds, n, s, arm) -> float:
    c = curve(d, ds, n, s, arm)
    if c.empty:
        return np.nan
    hit = c[c.rel_gap > GAP]
    return float(hit.step.iloc[0]) if len(hit) else np.inf


def fit(d, ds, n, s, arm, col):
    r = d[(d.kind == "fit") & (d.dataset == ds) & (d.n == n) & (d.seed == s) & (d.arm == arm) & (d.failed == 0)]
    return float(r[col].iloc[0]) if len(r) and pd.notna(r[col].iloc[0]) else np.nan


def mem(d, ds, n, s, arm, which, col):
    r = d[(d.kind == "mem") & (d.dataset == ds) & (d.n == n) & (d.seed == s) & (d.arm == arm) & (d.which == which)
          & (d.failed == 0)]
    return float(r[col].iloc[0]) if len(r) else np.nan


# ============================================================================================ gate

def g1(d) -> dict:
    out = {}
    e93 = pd.read_csv(ROOT / "outputs" / "hpc_E93_laplace_d32" / "rows.csv")
    for arm in ARMS:
        pr = []
        for n in (32, 2048):
            for s in SEEDS:
                r = e93[(e93.n == n) & (e93.seed == s) & (e93.d == 32) & (e93.arm == ("kernel_em" if arm == "kernel" else arm))]
                pr.append((fit(d, "laplace", n, s, arm, "source_test_dsm"), float(r.dsm.iloc[0]) if len(r) else np.nan))
        ok = sum(1 for a, b in pr if np.isfinite(a) and np.isfinite(b) and abs(a / b - 1) <= 1e-3)
        out[f"G1 laplace {arm}"] = (ok >= 0.9 * len(pr), f"{ok}/{len(pr)} within 1e-3")
    src = pd.concat([pd.read_csv(f) for f in glob.glob(str(ROOT / "outputs" / "hpc_E98_kern*" / "kernels.csv"))]
                    + [pd.read_csv(ROOT / "outputs" / "hpc_E98_nets" / "nets.csv")], ignore_index=True)
    src = src[(src.metric == "dsm") & (src.level == -1)]

    def s98(n, s, arm):
        r = src[(src.n_req == n) & (src.seed == s) & (src.arm == ("energy" if arm == "kernel" else arm))]
        return float(r.value.iloc[0]) if len(r) else np.nan
    pr = [(fit(d, "hairpin", n, s, "kernel", "source_test_dsm"), s98(n, s, "kernel")) for n in SIZES["hairpin"] for s in SEEDS]
    ok = sum(1 for a, b in pr if np.isfinite(a) and np.isfinite(b) and abs(a / b - 1) <= 1e-6)
    out["G1 hairpin kernel"] = (ok >= 0.9 * len(pr), f"{ok}/{len(pr)} within 1e-6")
    for arm in NETS:
        good, msg = True, []
        for n in SIZES["hairpin"]:
            a = [fit(d, "hairpin", n, s, arm, "source_test_dsm") for s in SEEDS]
            b = [s98(n, s, arm) for s in SEEDS]
            r = np.median(a) / np.median(b) if all(np.isfinite(a + b)) else np.nan
            good &= bool(np.isfinite(r) and abs(r - 1) <= 0.03)
            msg.append(f"n {n} {r:.3f}")
        out[f"G1 hairpin {arm}"] = (good, "; ".join(msg))
    return out


# ============================================================================================ predictions

def p1(d):
    good, msg = True, []
    for ds in DATASETS:
        n = min(SIZES[ds])
        for arm in ("mlp", "transformer"):
            k = 0
            for s in SEEDS:
                c = curve(d, ds, n, s, arm)
                k += bool(len(c) and c.step.iloc[-1] == LAST_STEP and c.rel_gap.iloc[-1] > GAP)
            good &= k >= 3
            msg.append(f"{ds} {arm} {k}/4")
    return good, "; ".join(msg)


def p2(d):
    good, msg = True, []
    for ds in DATASETS:
        for arm in NETS:
            med = [np.median([onset(d, ds, n, s, arm) for s in SEEDS]) for n in SIZES[ds]]
            mono = all(np.isfinite(m) or m == np.inf for m in med) and all(a <= b for a, b in zip(med[:-1], med[1:]))
            ok = mono and med[-1] > 32000
            good &= bool(ok)
            msg.append(f"{ds} {arm} " + "/".join("never" if m == np.inf else f"{m:.0f}" for m in med))
    return good, "; ".join(msg)


def p3(d):
    worst = {}
    for ds in DATASETS:
        g = d[(d.kind == "curve") & (d.dataset == ds) & (d.arm == "kernel")]
        need = len(SIZES[ds]) * len(SEEDS)
        tasks = g.groupby(["n", "seed"]).size()
        worst[ds] = (float(g.rel_gap.max()) if len(g) else np.nan, len(tasks) == need and g.rel_gap.notna().all())
    good = all(ok and np.isfinite(w) and w < 0.01 for w, ok in worst.values())
    return good, "; ".join(f"{ds} max {w:.4f}" + ("" if ok else " (missing)") for ds, (w, ok) in worst.items())


def p4(d):
    good, msg = True, []
    for ds in DATASETS:
        for arm in NETS:
            cells = [(fit(d, ds, n, s, arm, "selected"), onset(d, ds, n, s, arm)) for n in SIZES[ds] for s in SEEDS]
            k = sum(1 for a, b in cells if np.isfinite(a) and not np.isnan(b) and a <= b)
            good &= k >= 0.75 * len(cells)
            msg.append(f"{ds} {arm} {k}/{len(cells)}")
    return good, "; ".join(msg)


def p5(d):
    bad, tot = [], 0
    for ds in DATASETS:
        for arm in ARMS:
            for n in SIZES[ds]:
                for s in SEEDS:
                    tot += 1
                    f = mem(d, ds, n, s, arm, "selected", "f_mem")
                    if not (np.isfinite(f) and f <= 0.01):
                        bad.append(f"{ds} {arm} n {n} s {s} ({f:.3f})")
    return not bad, f"{tot - len(bad)}/{tot} at or below 1%" + (f"; above: {', '.join(bad[:8])}" if bad else "")


def p6(d):
    good, msg = True, []
    for ds in DATASETS:
        n = min(SIZES[ds])
        hits = {arm: sum(1 for s in SEEDS if mem(d, ds, n, s, arm, "last", "f_mem") >= 0.10) for arm in NETS}
        good &= any(k >= 3 for k in hits.values())
        msg.append(f"{ds} " + ", ".join(f"{a} {k}/4" for a, k in hits.items()))
    return good, "; ".join(msg)


def p7(d):
    good, msg = True, []
    for ds in DATASETS:
        n = min(SIZES[ds])
        for arm in NETS:
            k = sum(1 for s in SEEDS if mem(d, ds, n, s, arm, "last", "nn_kl") > mem(d, ds, n, s, arm, "selected", "nn_kl"))
            good &= k >= 3
            msg.append(f"{ds} {arm} {k}/4")
    return good, "; ".join(msg)


# ============================================================================================ descriptive

def d1(d) -> pd.DataFrame:
    c = d[d.kind == "curve"]
    return c.groupby(["dataset", "arm", "n", "step"])[["train_dsm", "test_dsm", "rel_gap", "val"]].median().reset_index()


def d2_d3(d) -> pd.DataFrame:
    rows = []
    for ds in DATASETS:
        for arm in ARMS:
            for n in SIZES[ds]:
                r = dict(dataset=ds, arm=arm, n=n,
                         onset=np.median([onset(d, ds, n, s, arm) for s in SEEDS]),
                         selected=np.median([fit(d, ds, n, s, arm, "selected") for s in SEEDS]))
                for which in ("selected", "last"):
                    for col in ("f_mem", "nn_kl", "med_ratio"):
                        r[f"{col}_{which}"] = np.median([mem(d, ds, n, s, arm, which, col) for s in SEEDS])
                rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    d = load()
    OUT.mkdir(parents=True, exist_ok=True)
    print("E117 gate G1 (G2: tests/test_e117_metrics.py)")
    for k, (ok, msg) in g1(d).items():
        print(f"  {k:24s} {'PASS' if ok else 'FAIL'}  {msg}")
    print("E117 predictions")
    for name, fn in (("P1", p1), ("P2", p2), ("P3", p3), ("P4", p4), ("P5", p5), ("P6", p6), ("P7", p7)):
        ok, msg = fn(d)
        print(f"  {name} {'CONFIRMED' if ok else 'FALSIFIED'}  {msg}")
    d1(d).to_csv(OUT / "curves.csv", index=False)
    t = d2_d3(d)
    t.to_csv(OUT / "onset_memorization.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
