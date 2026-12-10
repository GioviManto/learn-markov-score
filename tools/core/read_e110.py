#!/usr/bin/env python
"""Read E110 (long sequences: length transfer of denoising and generation) exactly as registered (E110.json).

Written on 10 Dec 2026 before any E110 output existed. Inputs: outputs/hpc_E110_*/e110.csv (one folder per job), and
for G1 the E109 rows (outputs/hpc_E109_*/e109.csv).

    PYTHONPATH=src python tools/core/read_e110.py        # prints G1-G2, P1-P6, D1, D3; writes outputs/E110_read/*.csv

Conventions: 'seed-paired' counts compare two arms on the same (dataset, k, seed, n, L); a missing or failed cell counts
against the prediction. The largest n: laplace/field 2048, hairpin 256, calcium 512, alanine 4096.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "E110_read"
SIZES = {"laplace": (32, 2048), "field": (32, 2048), "hairpin": (16, 256), "calcium": (16, 512), "alanine": (16, 4096)}
SEEDS = {"laplace": range(8), "field": range(8), "hairpin": range(8), "calcium": range(4), "alanine": range(4)}
K = {"calcium": 7}
DATASETS = tuple(SIZES)
ONE_D = ("laplace", "field", "hairpin", "calcium")
G1_TOL = {"laplace": 1e-3, "field": 1e-3, "hairpin": 1e-6, "calcium": 1e-6, "alanine": 1e-2}
LONG = 2048


def _load(pattern, name):
    fs = sorted(glob.glob(str(ROOT / "outputs" / pattern / name)))
    if not fs:
        return None
    d = pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True)
    key = ["dataset", "k", "seed", "n", "kind", "arm", "L"]
    if d.duplicated(key).any():
        raise SystemExit(f"duplicate rows across job folders ({pattern}): {d[d.duplicated(key)][key].head()}")
    return d


def load() -> pd.DataFrame:
    d = _load("hpc_E110_*", "e110.csv")
    if d is None:
        raise SystemExit("no outputs/hpc_E110_*/e110.csv yet")
    return d


def big(ds):
    return max(SIZES[ds])


def value(d, kind, ds, s, n, L, arm, col):
    r = d[(d.kind == kind) & (d.dataset == ds) & (d.k == K.get(ds, 0)) & (d.seed == s) & (d.n == n) & (d.L == L)
          & (d.arm == arm)]
    return float(r[col].iloc[0]) if len(r) else np.nan


def median(d, kind, ds, n, L, arm, col):
    v = [value(d, kind, ds, s, n, L, arm, col) for s in SEEDS[ds]]
    v = [x for x in v if np.isfinite(x)]
    return float(np.median(v)) if len(v) == len(SEEDS[ds]) else np.nan      # a missing seed makes the median missing


def paired(d, ds, n, L, a, b, col, kind="gen"):
    """(count of seeds with a < b, number of registered seeds); missing or NaN counts against."""
    wins = sum(1 for s in SEEDS[ds] if value(d, kind, ds, s, n, L, a, col) < value(d, kind, ds, s, n, L, b, col))
    return wins, len(SEEDS[ds])


def need(ds):
    return 3 if len(SEEDS[ds]) == 4 else 6


# ============================================================================================ gates

def g1(d) -> dict:
    ref = _load("hpc_E109_*", "e109.csv")
    out = {}
    if ref is None:
        return {ds: dict(ok=0, total=0, passed=None) for ds in DATASETS}
    for ds in DATASETS:
        ok = tot = 0
        worst = 0.0
        for n in SIZES[ds]:
            for s in SEEDS[ds]:
                for arm, tol in (("kernel", G1_TOL[ds]), ("transformer", 1e-3)):
                    tot += 1
                    a = value(d, "dsm", ds, s, n, 32, arm, "dsm")
                    r = ref[(ref.kind == "dsm") & (ref.dataset == ds) & (ref.k == K.get(ds, 0)) & (ref.seed == s)
                            & (ref.n == n) & (ref.L == 32) & (ref.arm == arm)]
                    if not len(r) or not np.isfinite(a):
                        continue
                    rel = abs(a - float(r.dsm.iloc[0])) / abs(float(r.dsm.iloc[0]))
                    worst = max(worst, rel)
                    ok += int(rel <= tol)
        out[ds] = dict(ok=ok, total=tot, worst_rel=worst, passed=ok >= 0.9 * tot)
    return out


def g2(d) -> dict:
    out = {}
    for ds in ("laplace", "field"):
        for n in SIZES[ds]:
            c = sum(1 for s in SEEDS[ds] if value(d, "gen", ds, s, n, LONG, "oracle", "pair_sw2")
                    <= 1.5 * value(d, "gen", ds, s, n, LONG, "exact", "pair_sw2"))
            out[(ds, n)] = (c, len(SEEDS[ds]), c >= 7)
    return out


# ============================================================================================ predictions

def predictions(d) -> dict:
    P = {}
    det, ok = {}, True
    for ds in DATASETS:
        n = big(ds)
        base = median(d, "dsm", ds, n, 32, "kernel", "dsm")
        r = {L: median(d, "dsm", ds, n, L, "kernel", "dsm") / base for L in (512, LONG)}
        det[ds] = {L: round(v, 4) for L, v in r.items()}
        ok &= all(np.isfinite(v) and v <= 1.01 for v in r.values())
    P["P1"] = (ok, det)

    det, ok = {}, True
    for ds in ONE_D:
        n = big(ds)
        v = median(d, "dsm", ds, n, LONG, "window", "dsm") / median(d, "dsm", ds, n, 32, "window", "dsm")
        det[ds] = round(v, 4)
        ok &= bool(np.isfinite(v) and v <= 1.01)
    P["P2"] = (ok, det)

    det, c = {}, 0
    for ds in DATASETS:
        n = big(ds)
        v = median(d, "dsm", ds, n, LONG, "transformer", "dsm") / median(d, "dsm", ds, n, 32, "transformer", "dsm")
        det[ds] = round(v, 4)
        c += int(np.isfinite(v) and v > 1.03)
    P["P3"] = (c >= 3, {"ratios_2048_over_32": det, "datasets_above_1.03": c})

    det, c = {}, 0
    for ds in DATASETS:
        w, t = paired(d, ds, big(ds), LONG, "kernel", "transformer", "pair_sw2")
        det[ds] = (w, t)
        c += int(w >= need(ds))
    P["P4"] = (c >= 4, {"per_dataset": det, "datasets_passing": c})

    det, ok = {}, True
    for ds in ("hairpin", "field", "alanine"):
        w, t = paired(d, ds, big(ds), LONG, "kernel", "transformer", "dwell_w1")
        det[ds] = (w, t)
        ok &= w >= need(ds)
    P["P5"] = (ok, det)

    det, ok = {}, True
    for ds in ("laplace", "field"):
        c = 0
        for s in SEEDS[ds]:
            et = value(d, "dsm", ds, s, 2048, 512, "tfm_d512", "excess")
            ek = value(d, "dsm", ds, s, 2048, 512, "kernel", "excess")
            c += int(np.isfinite(et) and np.isfinite(ek) and et >= 2.0 * ek)
        det[ds] = (c, len(SEEDS[ds]))
        ok &= c >= 6
    P["P6"] = (ok, det)
    return P


# ============================================================================================ descriptive

def d1(d) -> tuple[pd.DataFrame, pd.DataFrame]:
    dsm = d[d.kind == "dsm"].groupby(["dataset", "n", "arm", "L"]).dsm.median().unstack("L")
    ratio = dsm.div(dsm[32], axis=0)
    cols = ["pair_sw2", "w1", "acf_err", "acf_long_err", "cross_err", "dwell_w1", "dwell_ratio", "sw2"]
    gen = d[d.kind == "gen"].groupby(["dataset", "n", "L", "arm"])[cols].median()
    return dsm.join(ratio, rsuffix="_ratio"), gen


def d3(d) -> pd.DataFrame:
    return d[d.kind == "gen"].groupby(["dataset", "arm", "L"]).sec_per_site.median().unstack("L")


def main() -> None:
    d = load()
    cells = d[["dataset", "k", "seed", "n"]].drop_duplicates().shape[0]
    print(f"E110: {len(d)} rows, {cells} cells")
    print("\nG1 (kernel and transformer DSM at L = 32 equal E109's):")
    for ds, v in g1(d).items():
        verdict = "NOT EVALUATED (no E109 rows)" if v["passed"] is None else ("PASS" if v["passed"] else "FAIL")
        print(f"  {ds:8s} {v['ok']}/{v['total']}, worst {v.get('worst_rel', np.nan):.2e} -> {verdict}")
    print("\nG2 (oracle pair_sw2 at L = 2048 within 1.5x exact, >= 7/8):")
    for (ds, n), (c, t, p) in g2(d).items():
        print(f"  {ds:8s} n={n:5d} {c}/{t} -> {'PASS' if p else 'FAIL'}")
    print("\nPredictions:")
    for name, (ok, detail) in predictions(d).items():
        print(f"  {name}: {'CONFIRMED' if ok else 'FALSIFIED'}  {detail}")
    OUT.mkdir(parents=True, exist_ok=True)
    dsm, gen = d1(d)
    dsm.to_csv(OUT / "dsm_by_length.csv")
    gen.to_csv(OUT / "gen_by_length.csv")
    t3 = d3(d)
    t3.to_csv(OUT / "sec_per_site.csv")
    with pd.option_context("display.width", 220, "display.max_rows", 600, "display.float_format", "{:.4f}".format):
        print("\nD1 test DSM by length (seed medians) and ratio to L = 32:\n" + dsm.to_string())
        print("\nD1 generation metrics by length (seed medians):\n" + gen.to_string())
        print("\nD3 seconds per generated site:\n" + t3.to_string())


if __name__ == "__main__":
    sys.exit(main())
