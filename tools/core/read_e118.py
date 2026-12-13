#!/usr/bin/env python
"""Read E118 (Table 1 at d = 128: trained at 32 and scored at 128, and trained at 128) exactly as registered (E118.json).

Written on 13 Dec 2026 before any E118 output existed. Inputs: outputs/hpc_E118_*/{synth,hairpin,calcium}.csv, and the
frozen sources: E93 (outputs/hpc_E93_{laplace,field}_d{32,128}/rows.csv), E98 (hpc_E98_kern, hpc_E98_nets), E96
(hpc_E96_kern_*, hpc_E96_nets), E110 (hpc_E110_*/e110.csv, the kernel at L = 128).

    PYTHONPATH=src python tools/core/read_e118.py     # prints G1-G3, P1-P5 and the d = 128 block; writes outputs/E118_read

Aggregates as Table 1: the median over seeds (laplace, field, hairpin); calcium the mean over seeds per dataset, then the
mean over the 10 datasets. A missing or failed cell makes its aggregate missing and counts against a prediction.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "E118_read"
COLS = ("laplace", "field", "hairpin", "calcium")
SYNTH = ("laplace", "field")
SIZES = {"laplace": (32, 2048), "field": (32, 2048), "hairpin": (16, 256), "calcium": (16, 512)}
SEEDS = {"laplace": range(8), "field": range(8), "hairpin": range(8), "calcium": range(4)}
KS = {"calcium": range(1, 11)}
NETS = ("mlp", "window", "transformer")
LONG_MODE = {"mlp": "slide", "window": "direct", "transformer": "slide"}


def _glob(pattern):
    fs = sorted(glob.glob(str(ROOT / "outputs" / pattern)))
    return pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True) if fs else None


def load() -> dict:
    d = _glob("hpc_E118_*/*.csv")
    if d is None:
        raise SystemExit("no outputs/hpc_E118_*/*.csv yet")
    d = d[d.failed.fillna(0) == 0]
    key = ["dataset", "k", "seed", "n", "arm", "train_d", "test_d", "mode"]
    if d.duplicated(key).any():
        raise SystemExit(f"duplicate rows: {d[d.duplicated(key)][key].head()}")
    e93 = _glob("hpc_E93_*_d32/rows.csv")
    e93 = pd.concat([e93, _glob("hpc_E93_*_d128/rows.csv")], ignore_index=True)
    e93 = e93[e93.failed.fillna(0) == 0]
    e98 = pd.concat([_glob("hpc_E98_kern*/kernels.csv"), _glob("hpc_E98_nets/nets.csv")], ignore_index=True)
    e98 = e98[(e98.metric == "dsm") & (e98.level == -1) & (e98.failed.fillna(0) == 0)]
    e96 = pd.concat([_glob("hpc_E96_kern_*/kernels.csv"), _glob("hpc_E96_nets/nets.csv")], ignore_index=True)
    e96 = e96[(e96.metric == "dsm") & (e96.level == -1)]
    if "failed" in e96:
        e96 = e96[e96.failed.fillna(0) == 0]
    e110 = _glob("hpc_E110_*/e110.csv")
    return dict(d=d, e93=e93, e98=e98, e96=e96, e110=e110)


# ============================================================================================ cell values

def _e93(S, ds, d, s, n, model):
    e = S["e93"]
    r = e[(e.dataset == ds) & (e.d == d) & (e.n == n) & (e.seed == s) & (e.arm == ("kernel_em" if model == "kernel" else model))]
    return float(r.dsm.iloc[0]) if len(r) else np.nan


def cell(S, ds, k, s, n, model, train_d, test_d=128, mode=None):
    """One cell's test DSM; model 'kernel' or a network; mode defaults to Table 1's fair one (slid MLP and transformer)."""
    if ds in SYNTH and model == "kernel":
        if train_d == 32 and test_d == 128:                           # E110's kernel at L = 128 (E93's EM refit)
            e = S["e110"]
            r = e[(e.kind == "dsm") & (e.arm == "kernel") & (e.dataset == ds) & (e.seed == s) & (e.n == n) & (e.L == 128)]
            return float(r.dsm.iloc[0]) if len(r) else np.nan
        return _e93(S, ds, train_d, s, n, model) if train_d == test_d else np.nan
    if ds in SYNTH and train_d == 128:                                # E93's networks trained at 128
        return _e93(S, ds, 128, s, n, model)
    if mode is None:
        mode = "direct" if (test_d == train_d or model in ("kernel", "window")) else LONG_MODE[model]
    d = S["d"]
    r = d[(d.dataset == ds) & (d.k == k) & (d.seed == s) & (d.n == n) & (d.arm == model) & (d.train_d == train_d)
          & (d.test_d == test_d) & (d["mode"] == mode)]
    return float(r.dsm.iloc[0]) if len(r) else np.nan


def source(S, ds, k, s, n, model):
    """The source's frozen test DSM at d = 32 (Table 1's d = 32 cell)."""
    if ds in SYNTH:
        return _e93(S, ds, 32, s, n, model)
    arm = "energy" if model == "kernel" else model
    e = S["e98"] if ds == "hairpin" else S["e96"]
    sel = (e.seed == s) & (e.n_req == n) & (e.arm == arm)
    if ds == "calcium":
        sel &= e.dataset == k
    r = e[sel]
    return float(r.value.iloc[0]) if len(r) else np.nan


def agg(fn, ds, n):
    """Table 1's aggregate of fn(k, seed)."""
    if ds == "calcium":
        per = []
        for k in KS["calcium"]:
            v = [fn(k, s) for s in SEEDS[ds]]
            per.append(np.mean(v) if all(np.isfinite(v)) else np.nan)
        return float(np.mean(per)) if all(np.isfinite(per)) else np.nan
    v = [fn(0, s) for s in SEEDS[ds]]
    return float(np.median(v)) if all(np.isfinite(v)) else np.nan


def pairs(ds):
    return [(k, s) for k in (KS["calcium"] if ds == "calcium" else (0,)) for s in SEEDS[ds]]


def count_ok(S, ds, n, a, b):
    """(cells with a < b, required, total): >= 6/8 seeds, or >= 75% of calcium's (dataset, seed) pairs."""
    pr = pairs(ds)
    wins = sum(1 for k, s in pr if a(k, s) < b(k, s))
    need = int(np.ceil(0.75 * len(pr))) if ds == "calcium" else 6
    return wins, need, len(pr)


# ============================================================================================ gates

def gates(S) -> dict:
    out = {}
    for ds in COLS:
        for m in NETS:
            if ds in SYNTH:
                pr = [(cell(S, ds, 0, s, n, m, 32, 32), source(S, ds, 0, s, n, m)) for n in SIZES[ds] for s in SEEDS[ds]]
                ok = sum(1 for a, b in pr if np.isfinite(a) and np.isfinite(b) and abs(a / b - 1) <= 1e-3)
                out[f"G1 {ds} {m}"] = (ok >= 0.9 * len(pr), f"{ok}/{len(pr)} cells within 1e-3")
            else:
                msg, good = [], True
                for n in SIZES[ds]:
                    a = agg(lambda k, s: cell(S, ds, k, s, n, m, 32, 32), ds, n)
                    b = agg(lambda k, s: source(S, ds, k, s, n, m), ds, n)
                    r = a / b
                    good &= bool(np.isfinite(r) and abs(r - 1) <= 0.02)
                    msg.append(f"n {n}: {a:.4f} vs {b:.4f}")
                out[f"G1 {ds} {m}"] = (good, "; ".join(msg))
    for ds in ("hairpin", "calcium"):
        pr = [(cell(S, ds, k, s, n, "kernel", 32, 32), source(S, ds, k, s, n, "kernel")) for n in SIZES[ds]
              for k, s in pairs(ds)]
        ok = sum(1 for a, b in pr if np.isfinite(a) and np.isfinite(b) and abs(a / b - 1) <= 1e-6)
        out[f"G2 {ds}"] = (ok >= 0.9 * len(pr), f"{ok}/{len(pr)} cells within 1e-6")
    e = S["e110"]
    bad, tot = 0, 0
    for ds, k in (("hairpin", 0), ("calcium", 7)):
        for n in SIZES[ds]:
            for s in SEEDS[ds]:
                r = e[(e.kind == "dsm") & (e.arm == "kernel") & (e.dataset == ds) & (e.seed == s) & (e.n == n) & (e.L == 128)]
                a = cell(S, ds, k, s, n, "kernel", 32, 128)
                tot += 1
                bad += not (len(r) and np.isfinite(a) and abs(a / float(r.dsm.iloc[0]) - 1) <= 1e-6)
    out["G3"] = (bad == 0, f"{tot - bad}/{tot} cells within 1e-6")
    return out


# ============================================================================================ predictions

def p1(S):
    good, msg = True, []
    for ds in COLS:
        for n in SIZES[ds]:
            w, need, tot = count_ok(S, ds, n, lambda k, s: cell(S, ds, k, s, n, "transformer", 32, 128, "slide"),
                                    lambda k, s: cell(S, ds, k, s, n, "transformer", 32, 128, "plain"))
            good &= w >= need
            msg.append(f"{ds} n {n} {w}/{tot}")
    return good, "; ".join(msg)


def p2(S):
    good, msg = True, []
    for ds in COLS:
        n = min(SIZES[ds])
        w, need, tot = count_ok(S, ds, n, lambda k, s: cell(S, ds, k, s, n, "mlp", 32, 128),
                                lambda k, s: cell(S, ds, k, s, n, "mlp", 128, 128))
        good &= w >= need
        msg.append(f"{ds} {w}/{tot}")
    return good, "; ".join(msg)


def _ratio_pred(S, model, tol):
    good, msg = True, []
    for ds in COLS:
        n = max(SIZES[ds])
        r = agg(lambda k, s: cell(S, ds, k, s, n, model, 32, 128), ds, n) / agg(
            lambda k, s: cell(S, ds, k, s, n, model, 128, 128), ds, n)
        good &= bool(np.isfinite(r) and abs(r - 1) <= tol)
        msg.append(f"{ds} {r:.4f}")
    return good, "; ".join(msg)


def p3(S):
    return _ratio_pred(S, "kernel", 0.01)


def p4(S):
    return _ratio_pred(S, "window", 0.01)


def block(S) -> pd.DataFrame:
    rows = []
    for ds in COLS:
        for n in SIZES[ds]:
            r = dict(column=ds, n=n)
            for m in ("kernel",) + NETS:
                r[f"{m}_d32"] = agg(lambda k, s: source(S, ds, k, s, n, m), ds, n)
                r[f"{m}_32to128"] = agg(lambda k, s: cell(S, ds, k, s, n, m, 32, 128), ds, n)
                r[f"{m}_128"] = agg(lambda k, s: cell(S, ds, k, s, n, m, 128, 128), ds, n)
            r["transformer_32to128_plain"] = agg(lambda k, s: cell(S, ds, k, s, n, "transformer", 32, 128, "plain"), ds, n)
            rows.append(r)
    return pd.DataFrame(rows)


def p5(S, B):
    ok, msg = 0, []
    for ds in COLS:
        r = B[(B.column == ds) & (B.n == min(SIZES[ds]))].iloc[0]
        best = {m: min(r[f"{m}_32to128"], r[f"{m}_128"]) if all(np.isfinite([r[f"{m}_32to128"], r[f"{m}_128"]]))
                else np.nan for m in ("kernel",) + NETS}               # amendment 2026-12-13: every model at its better length
        lowest = all(np.isfinite(list(best.values()))) and all(best["kernel"] < best[m] for m in NETS)
        ok += bool(lowest)
        msg.append(f"{ds} " + ", ".join(f"{m} {v:.4f}" for m, v in best.items()))
    return ok >= 3, "; ".join(msg)


def main() -> None:
    S = load()
    OUT.mkdir(parents=True, exist_ok=True)
    print("E118 gates")
    for k, (ok, msg) in gates(S).items():
        print(f"  {k:24s} {'PASS' if ok else 'FAIL'}  {msg}")
    B = block(S)
    print("E118 predictions")
    for name, (ok, msg) in (("P1", p1(S)), ("P2", p2(S)), ("P3", p3(S)), ("P4", p4(S)), ("P5", p5(S, B))):
        print(f"  {name} {'CONFIRMED' if ok else 'FALSIFIED'}  {msg}")
    B.to_csv(OUT / "table1_d128.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(B.round(4).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
