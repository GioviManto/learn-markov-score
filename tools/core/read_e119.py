#!/usr/bin/env python
"""Read E119 (fair length test: fixed-size networks run window by window) exactly as registered (E119.json).

Written on 13 Dec 2026 before any E119 output existed. Inputs: outputs/hpc_E119_*/e119.csv (one folder per job), and
E110's and E112's frozen rows (outputs/hpc_E110_*/e110.csv, outputs/hpc_E112_*/e112.csv).

    PYTHONPATH=src python tools/core/read_e119.py      # prints G1-G5, P1-P7, D1; writes outputs/E119_read/*.csv

Conventions as read_e110: a missing or failed cell counts against the prediction; seed medians need every registered
seed. The largest n: laplace/field 2048, hairpin 256, calcium 512, alanine 4096.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "E119_read"
SIZES = {"laplace": (32, 2048), "field": (32, 2048), "hairpin": (16, 256), "calcium": (16, 512), "alanine": (16, 4096)}
SEEDS = {"laplace": range(8), "field": range(8), "hairpin": range(8), "calcium": range(4), "alanine": range(4)}
K = {"calcium": 7}
DATASETS = tuple(SIZES)
ONE_D = ("laplace", "field", "hairpin", "calcium")
FORECAST = ("laplace", "field", "hairpin", "calcium")
LENGTHS = (32, 128, 512, 2048)
KEY = ["dataset", "k", "seed", "n", "kind", "arm", "L"]


def _load(pattern, name, key=KEY):
    fs = sorted(glob.glob(str(ROOT / "outputs" / pattern / name)))
    if not fs:
        return None
    d = pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True)
    key = [c for c in key if c in d.columns]
    if d.duplicated(key).any():
        raise SystemExit(f"duplicate rows across job folders ({pattern}): {d[d.duplicated(key)][key].head()}")
    return d


def load():
    d = _load("hpc_E119_*", "e119.csv")
    if d is None:
        raise SystemExit("no outputs/hpc_E119_*/e119.csv yet")
    e110 = _load("hpc_E110_*", "e110.csv")
    e112 = _load("hpc_E112_*", "e112.csv", ["dataset", "k", "seed", "n", "kind", "arm", "task"])
    return d, e110, e112


def big(ds):
    return max(SIZES[ds])


def value(d, kind, ds, s, n, L, arm, col):
    if d is None:
        return np.nan
    r = d[(d.kind == kind) & (d.dataset == ds) & (d.k == K.get(ds, 0)) & (d.seed == s) & (d.n == n) & (d.L == L)
          & (d.arm == arm)]
    return float(r[col].iloc[0]) if len(r) else np.nan


def median(d, kind, ds, n, L, arm, col="dsm"):
    v = [value(d, kind, ds, s, n, L, arm, col) for s in SEEDS[ds]]
    v = [x for x in v if np.isfinite(x)]
    return float(np.median(v)) if len(v) == len(SEEDS[ds]) else np.nan


def need(ds):
    return 3 if len(SEEDS[ds]) == 4 else 6


def _fc(e112, ds, s, n, arm, col="crps"):
    if e112 is None:
        return np.nan
    r = e112[(e112.kind == "cond") & (e112.dataset == ds) & (e112.k == K.get(ds, 0)) & (e112.seed == s) & (e112.n == n)
             & (e112.arm == arm) & (e112.task == "forecast_long")]
    return float(r[col].iloc[0]) if len(r) else np.nan


def _fc119(d, ds, s, n, arm, col="crps"):
    r = d[(d.kind == "cond") & (d.dataset == ds) & (d.k == K.get(ds, 0)) & (d.seed == s) & (d.n == n) & (d.arm == arm)]
    return float(r[col].iloc[0]) if len(r) else np.nan


def _share(pairs, tol):
    ok = [abs(a / b - 1.0) <= tol for a, b in pairs if np.isfinite(a) and np.isfinite(b) and b != 0]
    return sum(ok), len(pairs)


# ============================================================================================ gates

def gates(d, e110, e112) -> dict:
    out = {}
    for ds in DATASETS:
        pairs = [(value(d, "dsm", ds, s, n, L, "tfm_plain", "dsm"), value(e110, "dsm", ds, s, n, L, "transformer", "dsm"))
                 for n in SIZES[ds] for s in SEEDS[ds] for L in LENGTHS]
        k, m = _share(pairs, 1e-3)
        out[f"G1 {ds}"] = (k >= 0.95 * m, f"{k}/{m} (cell, L) within 1e-3")
    bad = 0
    total = 0
    for ds in DATASETS:
        for n in SIZES[ds]:
            for s in SEEDS[ds]:
                ref = value(d, "dsm", ds, s, n, 32, "tfm_plain", "dsm")
                arms = [("tfm_slide", ref), ("tfm_avg", ref)]
                if ds in ONE_D:
                    arms.append(("mlp_avg", value(d, "dsm", ds, s, n, 32, "mlp_slide", "dsm")))
                for a, r in arms:
                    total += 1
                    v = value(d, "dsm", ds, s, n, 32, a, "dsm")
                    bad += not (np.isfinite(v) and np.isfinite(r) and abs(v / r - 1.0) <= 1e-9)
    out["G2"] = (bad == 0, f"{total - bad}/{total} identical at L = 32")
    for ds in ONE_D:
        pairs = [(value(d, "dsm", ds, s, n, L, "window_slide", "dsm"), value(e110, "dsm", ds, s, n, L, "window", "dsm"))
                 for n in SIZES[ds] for s in SEEDS[ds] for L in LENGTHS]
        k, m = _share(pairs, 1e-3)
        out[f"G3 {ds}"] = (k >= 0.95 * m, f"{k}/{m} (cell, L) within 1e-3")
    fit = d[(d.kind == "fit") & (d.arm == "transformer")]
    n_cells = sum(len(SIZES[ds]) * len(SEEDS[ds]) for ds in DATASETS)
    zero = int((fit.far_bias_absmax == 0.0).sum())
    out["G4"] = (zero == n_cells, f"{zero}/{n_cells} transformers with the far entries exactly 0")
    for ds in FORECAST:
        pairs = [(_fc119(d, ds, s, n, "tfm_plain_replace"), _fc(e112, ds, s, n, "transformer_replace"))
                 for n in SIZES[ds] for s in SEEDS[ds]]
        k, m = _share(pairs, 1e-3)
        out[f"G5 {ds}"] = (k >= 0.9 * m, f"{k}/{m} cells within 1e-3")
    return out


def provisional(g: dict) -> set:
    return {ds for ds in DATASETS if not g.get(f"G1 {ds}", (True,))[0]}


# ============================================================================================ predictions

def p1(d):
    lines, ok = [], 0
    for ds in DATASETS:
        n = big(ds)
        b = median(d, "dsm", ds, n, 32, "tfm_slide")
        r = [median(d, "dsm", ds, n, L, "tfm_slide") / b for L in (512, 2048)]
        good = all(np.isfinite(x) and x <= 1.02 for x in r)
        ok += good
        lines.append(f"{ds}: {r[0]:.3f} / {r[1]:.3f}")
    return ok == len(DATASETS), "; ".join(lines)


def p2(d):
    lines, ok = [], 0
    for ds in ONE_D:
        n = big(ds)
        r = median(d, "dsm", ds, n, 2048, "mlp_slide") / median(d, "dsm", ds, n, 32, "mlp_slide")
        ok += bool(np.isfinite(r) and r <= 1.02)
        lines.append(f"{ds}: {r:.3f}")
    return ok == len(ONE_D), "; ".join(lines)


def p3(d):
    lines, ok = [], 0
    for ds in DATASETS:
        n, wins = big(ds), 0
        for s in SEEDS[ds]:
            e = [abs(value(d, "gen", ds, s, n, L, "tfm_slide", "acf1_gen") - value(d, "gen", ds, s, n, L, "tfm_slide",
                                                                                  "acf1_ref")) for L in (32, 2048)]
            wins += bool(np.isfinite(e[0]) and np.isfinite(e[1]) and e[1] <= e[0] + 0.05)
        ok += wins >= need(ds)
        lines.append(f"{ds}: {wins}/{len(SEEDS[ds])}")
    return ok == len(DATASETS), "; ".join(lines)


def p4(d):
    lines, ok = [], 0
    for ds in DATASETS:
        n, r = big(ds), {}
        for L in (128, 2048):
            pl, fx, sd = (median(d, "dsm", ds, n, L, a) for a in ("tfm_plain", "tfm_biasfix", "tfm_slide"))
            r[L] = (pl - fx) / (pl - sd) if np.isfinite(pl - sd) and (pl - sd) >= 0.01 * sd else np.nan
        good = np.isfinite(r[128]) and np.isfinite(r[2048]) and r[128] >= 0.5 and r[2048] < 0.5
        ok += bool(good)
        lines.append(f"{ds}: r128 {r[128]:.2f}, r2048 {r[2048]:.2f}")
    return ok >= 3, "; ".join(lines)


def p5(d):
    lines, ok = [], 0
    for ds in DATASETS:
        n = big(ds)
        r = median(d, "dsm", ds, n, 2048, "tfm_local") / median(d, "dsm", ds, n, 2048, "tfm_slide")
        ok += bool(np.isfinite(r) and abs(r - 1.0) <= 0.02)
        lines.append(f"{ds}: {r:.3f}")
    return ok >= 4, "; ".join(lines)


def p6(d, e110):
    held, total, lines = 0, 0, []
    for ds in DATASETS:
        for n in SIZES[ds]:
            for arm in (("tfm_slide", "mlp_slide") if ds in ONE_D else ("tfm_slide",)):
                sg = [np.sign(median(d, "dsm", ds, n, L, arm) - median(e110, "dsm", ds, n, L, "kernel")) for L in (32, 2048)]
                same = bool(np.isfinite(sg[0]) and np.isfinite(sg[1]) and sg[0] == sg[1])
                held += same
                total += 1
                if not same:
                    lines.append(f"{ds} n {n} {arm}")
    return held >= 0.8 * total, f"{held}/{total} keep their sign" + (f" (flipped: {', '.join(lines)})" if lines else "")


def p7(d, e112):
    lines, ok = [], 0
    for ds in FORECAST:
        good = True
        parts = []
        for n in SIZES[ds]:
            wins = sum(1 for s in SEEDS[ds] if _fc119(d, ds, s, n, "tfm_slide_replace") <= _fc(e112, ds, s, n,
                                                                                               "transformer_replace"))
            good &= wins >= need(ds)
            parts.append(f"n {n} {wins}/{len(SEEDS[ds])}")
        ok += good
        lines.append(f"{ds}: " + ", ".join(parts))
    return ok >= 3, "; ".join(lines)


# ============================================================================================ descriptive

def d1(d, e110) -> pd.DataFrame:
    rows = []
    for ds in DATASETS:
        for n in SIZES[ds]:
            for L in LENGTHS:
                r = dict(dataset=ds, n=n, L=L)
                for a in ("kernel", "window", "transformer", "tfm_d128", "tfm_d512"):
                    r[f"e110_{a}"] = median(e110, "dsm", ds, n, L, a)
                for a in ("tfm_plain", "tfm_biasfix", "tfm_local", "tfm_slide", "tfm_avg", "mlp_slide", "mlp_avg",
                          "window_slide"):
                    r[a] = median(d, "dsm", ds, n, L, a)
                rows.append(r)
    return pd.DataFrame(rows)


def d2(d, e110) -> pd.DataFrame:
    rows = []
    for ds in DATASETS:
        for n in SIZES[ds]:
            for L in LENGTHS:
                for src, a in ((e110, "kernel"), (e110, "window"), (e110, "transformer"), (d, "tfm_slide"),
                               (d, "mlp_slide")):
                    rows.append(dict(dataset=ds, n=n, L=L, arm=a, **{c: median(src, "gen", ds, n, L, a, c) for c in
                                                                     ("acf1_gen", "acf1_ref", "w1", "pair_sw2",
                                                                      "acf_long_err", "dwell_ratio")}))
    return pd.DataFrame(rows)


def main() -> None:
    d, e110, e112 = load()
    OUT.mkdir(parents=True, exist_ok=True)
    g = gates(d, e110, e112)
    print("E119 gates")
    for k, (ok, msg) in g.items():
        print(f"  {k:12s} {'PASS' if ok else 'FAIL'}  {msg}")
    prov = provisional(g)
    if prov:
        print(f"  verdicts on {sorted(prov)} are PROVISIONAL (G1)")
    print("E119 predictions")
    for name, (ok, msg) in (("P1", p1(d)), ("P2", p2(d)), ("P3", p3(d)), ("P4", p4(d)), ("P5", p5(d)),
                            ("P6", p6(d, e110)), ("P7", p7(d, e112))):
        print(f"  {name} {'CONFIRMED' if ok else 'FALSIFIED'}  {msg}")
    t1 = d1(d, e110)
    t1.to_csv(OUT / "dsm_by_length.csv", index=False)
    d2(d, e110).to_csv(OUT / "gen_by_length.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(t1.round(4).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
