#!/usr/bin/env python
"""Read E112 (conditional generation: forecasting and gap-filling) exactly as registered (E112.json, with the amendment
of 10 Dec 2026 on coverage and G1).

Written on 10 Dec 2026 before any E112 output existed. Inputs: outputs/hpc_E112_*/e112.csv; for G1 the E109 fit rows.

    PYTHONPATH=src python tools/core/read_e112.py        # prints G1-G2, P1-P5, D1-D2; writes outputs/E112_read/*.csv

Seed-paired counts compare two arms on the same (dataset, k, seed, n, task); a missing or failed cell counts against.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "E112_read"
SIZES = {"laplace": (32, 2048), "field": (32, 2048), "hairpin": (16, 256), "calcium": (16, 512)}
SEEDS = {"laplace": range(8), "field": range(8), "hairpin": range(8), "calcium": range(4)}
K = {"calcium": 7}
DATASETS = tuple(SIZES)
SHORT = ("forecast", "impute")
BAND = (0.85, 0.92)


def _load(pattern, name):
    fs = sorted(glob.glob(str(ROOT / "outputs" / pattern / name)))
    return pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True) if fs else None


def load() -> pd.DataFrame:
    d = _load("hpc_E112_*", "e112.csv")
    if d is None:
        raise SystemExit("no outputs/hpc_E112_*/e112.csv yet")
    key = ["dataset", "k", "seed", "n", "kind", "arm", "task"]
    d["task"] = d["task"].fillna("")
    if d.duplicated(key).any():
        raise SystemExit(f"duplicate rows across job folders: {d[d.duplicated(key)][key].head()}")
    return d


def value(d, ds, s, n, task, arm, col="crps"):
    r = d[(d.kind == "cond") & (d.dataset == ds) & (d.k == K.get(ds, 0)) & (d.seed == s) & (d.n == n)
          & (d.task == task) & (d.arm == arm)]
    return float(r[col].iloc[0]) if len(r) else np.nan


def median(d, ds, n, task, arm, col="crps"):
    v = [value(d, ds, s, n, task, arm, col) for s in SEEDS[ds]]
    return float(np.median(v)) if all(np.isfinite(v)) else np.nan


def paired(d, ds, n, task, a, b, col="crps"):
    return sum(1 for s in SEEDS[ds] if value(d, ds, s, n, task, a, col) < value(d, ds, s, n, task, b, col)), len(SEEDS[ds])


def need(ds):
    return 3 if len(SEEDS[ds]) == 4 else 6


def g1(d) -> dict:
    ref = _load("hpc_E109_*", "e109.csv")
    out = {}
    for ds in DATASETS:
        ok = tot = 0
        for n in SIZES[ds]:
            for s in SEEDS[ds]:
                f = d[(d.kind == "fit") & (d.dataset == ds) & (d.k == K.get(ds, 0)) & (d.seed == s) & (d.n == n)]
                tot += 1
                kern = f[f.arm == "kernel"]
                tfm = f[f.arm == "transformer"]
                good_k = ds == "calcium" or (len(kern) and float(kern.kernel_check.iloc[0]) <= 1e-8)
                good_t = False
                if ref is not None and len(tfm):
                    r = ref[(ref.kind == "fit") & (ref.arm == "transformer") & (ref.dataset == ds)
                            & (ref.k == K.get(ds, 0)) & (ref.seed == s) & (ref.n == n)]
                    if len(r):
                        good_t = (int(tfm.checkpoint.iloc[0]) == int(r.checkpoint.iloc[0])
                                  and abs(float(tfm.val.iloc[0]) - float(r.val.iloc[0])) <= 1e-3 * abs(float(r.val.iloc[0])))
                ok += int(bool(good_k) and bool(good_t))
        out[ds] = (ok, tot, ok >= 0.9 * tot)
    return out


def g2(d) -> dict:
    out = {}
    for ds in ("laplace", "field"):
        for n in SIZES[ds]:
            for task in ("forecast", "impute", "forecast_long"):
                o, oc = median(d, ds, n, task, "oracle"), median(d, ds, n, task, "oracle_cond")
                cov = median(d, ds, n, task, "oracle", "coverage")
                out[(ds, n, task)] = (round(abs(oc - o) / o, 4) if np.isfinite(o) else np.nan, round(cov, 3),
                                      bool(np.isfinite(o) and abs(oc - o) <= 0.02 * o and BAND[0] <= cov <= BAND[1]))
    return out


def predictions(d) -> dict:
    P = {}
    det, ok = {}, True
    for ds in ("laplace", "field", "hairpin"):
        for n in SIZES[ds]:
            for task in SHORT:
                w, t = paired(d, ds, n, task, "kernel_cond", "kernel_replace")
                det[(ds, n, task)] = (w, t)
                ok &= w >= need(ds)
    P["P1"] = (ok, det)

    det, ok = {}, True
    for ds in DATASETS:
        ns = [min(SIZES[ds])] + ([max(SIZES[ds])] if ds != "calcium" else [])
        for n in ns:
            for task in SHORT:
                w, t = paired(d, ds, n, task, "kernel_cond", "transformer_replace")
                det[(ds, n, task)] = (w, t)
                ok &= w >= need(ds)
    P["P2"] = (ok, det)

    det, ok = {}, True
    for ds in ("laplace", "field"):
        for task in SHORT:
            kc, o = median(d, ds, 2048, task, "kernel_cond"), median(d, ds, 2048, task, "oracle")
            ex = (kc - o) / o
            det[(ds, task)] = round(ex, 4)
            ok &= bool(np.isfinite(ex) and ex <= 0.02)
    P["P3"] = (ok, det)

    det, ok = {}, True
    for ds in DATASETS:
        w, t = paired(d, ds, max(SIZES[ds]), "forecast_long", "kernel_cond", "transformer_replace")
        det[ds] = (w, t)
        ok &= w >= need(ds)
    P["P4"] = (ok, det)

    det, ok = {}, True
    for ds in DATASETS:
        outside = 0
        for n in SIZES[ds]:
            for task in ("forecast", "impute", "forecast_long"):
                ck = median(d, ds, n, task, "kernel_cond", "coverage")
                ct = median(d, ds, n, task, "transformer_replace", "coverage")
                det[(ds, n, task)] = (round(ck, 3), round(ct, 3))
                ok &= bool(np.isfinite(ck) and BAND[0] <= ck <= BAND[1])
                outside += int(np.isfinite(ct) and not BAND[0] <= ct <= BAND[1])
        ok &= outside >= 1
    P["P5"] = (ok, det)
    return P


def main() -> None:
    d = load()
    print(f"E112: {len(d)} rows, {d[['dataset', 'k', 'seed', 'n']].drop_duplicates().shape[0]} cells")
    print("\nG1 (same kernels and transformers as E109):")
    for ds, (ok, tot, p) in g1(d).items():
        print(f"  {ds:8s} {ok}/{tot} -> {'PASS' if p else 'FAIL'}")
    print("\nG2 (true kernel: sampler CRPS within 2% of exact FFBS; coverage in 0.85-0.92):")
    for key, (rel, cov, p) in g2(d).items():
        print(f"  {key}: rel {rel}, coverage {cov} -> {'PASS' if p else 'FAIL'}")
    print("\nPredictions:")
    for name, (ok, det) in predictions(d).items():
        print(f"  {name}: {'CONFIRMED' if ok else 'FALSIFIED'}  {det}")
    OUT.mkdir(parents=True, exist_ok=True)
    c = d[d.kind == "cond"].groupby(["dataset", "n", "task", "arm"])[["crps", "energy_score", "coverage"]].median()
    c.to_csv(OUT / "summary.csv")
    with pd.option_context("display.width", 200, "display.max_rows", 500, "display.float_format", "{:.4f}".format):
        print("\nD1 seed medians:\n" + c.unstack("arm")["crps"].to_string())
        print("\nD1 coverage (seed medians):\n" + c.unstack("arm")["coverage"].to_string())


if __name__ == "__main__":
    sys.exit(main())
