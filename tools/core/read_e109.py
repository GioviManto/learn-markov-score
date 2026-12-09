#!/usr/bin/env python
"""Read E109 (generation and length transfer with the paper's models) exactly as registered (E109.json).

Written on 9 Dec 2026 before any E109 output existed. Inputs: outputs/hpc_E109_*/e109.csv (one folder per job), and, for
the gates and the descriptive comparisons, the frozen E93, E106, E98, E96 outputs.

    PYTHONPATH=src python tools/core/read_e109.py        # prints G1-G2, P1-P6, D2-D5; writes outputs/E109_read/*.csv

Conventions: 'seed-paired' counts compare two arms on the same (dataset, k, seed, n, L); a missing or failed cell counts
against the prediction. Calcium predictions use the seed median per dataset k.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "E109_read"
SIZES = {"laplace": (32, 2048), "field": (32, 2048), "hairpin": (16, 256), "calcium": (16, 512), "alanine": (16, 4096)}
SEEDS = {"laplace": range(8), "field": range(8), "hairpin": range(8), "calcium": range(4), "alanine": range(4)}
G1_TOL = {"laplace": 1e-3, "field": 1e-3, "hairpin": 1e-6, "calcium": 1e-6, "alanine": 1e-2}


def load() -> pd.DataFrame:
    fs = sorted(glob.glob(str(ROOT / "outputs" / "hpc_E109_*" / "e109.csv")))
    if not fs:
        raise SystemExit("no outputs/hpc_E109_*/e109.csv yet")
    d = pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True)
    key = ["dataset", "k", "seed", "n", "kind", "arm", "L"]
    if d.duplicated(key).any():
        raise SystemExit(f"duplicate rows across job folders: {d[d.duplicated(key)][key].head()}")
    return d


def cells(ds):
    ks = range(1, 11) if ds == "calcium" else (0,)
    return [(k, s, n) for n in SIZES[ds] for k in ks for s in SEEDS[ds]]


def gen(d, metric="pair_sw2"):
    g = d[d.kind == "gen"]
    return g.pivot_table(index=["dataset", "k", "seed", "n", "L"], columns="arm", values=metric, aggfunc="first")


def paired(d, ds, n, L, a="kernel", b="transformer", metric="pair_sw2"):
    """(count a < b over the registered seeds of ds; total), a missing cell counting against."""
    p = gen(d, metric)
    wins, tot = 0, 0
    for k, s, nn in cells(ds):
        if nn != n:
            continue
        tot += 1
        try:
            va, vb = p.loc[(ds, k, s, n, L), a], p.loc[(ds, k, s, n, L), b]
        except KeyError:
            continue
        wins += int(np.isfinite(va) and np.isfinite(vb) and va < vb)
    return wins, tot


# ------------------------------------------------------------------------------------------------ gates

def frozen_kernel_dsm() -> dict:
    out = {}
    for ds in ("laplace", "field"):
        r = pd.read_csv(ROOT / "outputs" / f"hpc_E93_{ds}_d32" / "rows.csv")
        r = r[(r.arm == "kernel_em") & (r.d == 32)]
        out.update({(ds, 0, int(x.seed), int(x.n)): float(x.dsm) for x in r.itertuples()})
    k = pd.read_csv(ROOT / "outputs" / "hpc_E106_kern_2d" / "kernels.csv", usecols=lambda c: c != "val_curve")
    k = k[(k.dataset == "alanine") & (k.arm == "ours") & (k.L == 32) & (k.metric == "dsm") & (k.level == -1)]
    out.update({("alanine", 0, int(x.seed), int(x.n_req)): float(x.value) for x in k.itertuples()})
    return out


def g1(d) -> dict:
    fz = frozen_kernel_dsm()
    dsm = d[(d.kind == "dsm") & (d.arm == "kernel") & (d.L == 32)].set_index(["dataset", "k", "seed", "n"]).dsm
    fit = d[(d.kind == "fit") & (d.arm == "kernel")].set_index(["dataset", "k", "seed", "n"])
    res = {}
    for ds in SIZES:
        ok, tot, worst = 0, 0, 0.0
        for k, s, n in cells(ds):
            tot += 1
            key = (ds, k, s, n)
            ref = fz.get(key) if ds in ("laplace", "field", "alanine") else (
                float(fit.loc[key, "frozen_dsm"]) if key in fit.index else None)
            if ref is None or key not in dsm.index:
                continue
            rel = abs(float(dsm.loc[key]) - ref) / ref
            worst = max(worst, rel)
            ok += int(rel <= G1_TOL[ds])
        res[ds] = dict(ok=ok, total=tot, worst_rel=worst, passed=ok >= 0.9 * tot)
    return res


def g2(d) -> dict:
    res = {}
    for ds in ("laplace", "field"):
        for n in SIZES[ds]:
            good = 0
            for m in ("pair_sw2", "sw2"):
                p = gen(d, m)
                c = 0
                for s in SEEDS[ds]:
                    try:
                        o, e = p.loc[(ds, 0, s, n, 32), "oracle"], p.loc[(ds, 0, s, n, 32), "exact"]
                    except KeyError:
                        continue
                    c += int(o <= 1.5 * e)
                good += int(c >= 7)
                res[(ds, n, m)] = c
            res[(ds, n, "passed")] = good == 2
    return res


# ------------------------------------------------------------------------------------------------ predictions

def predictions(d) -> dict:
    P = {}
    r = {(ds, n): paired(d, ds, n, 32) for ds in ("laplace", "field") for n in SIZES[ds]}
    P["P1"] = (all(w >= 6 for w, _ in r.values()), r)
    r = {n: paired(d, "hairpin", n, 32) for n in SIZES["hairpin"]}
    P["P2"] = (all(w >= 6 for w, _ in r.values()), r)
    r = {ds: paired(d, ds, max(SIZES[ds]), 128) for ds in ("laplace", "field", "hairpin")}
    P["P3"] = (all(w >= 6 for w, _ in r.values()), r)
    # P4a: kernel DSM at L = 128 <= 1.01 x at L = 32, seed medians, largest n (calcium: median over k of seed medians)
    k = d[(d.kind == "dsm") & (d.arm == "kernel")]
    r4a = {}
    for ds in ("laplace", "field", "hairpin", "calcium"):
        sub = k[(k.dataset == ds) & (k.n == max(SIZES[ds]))]
        med = sub.groupby(["k", "L"]).dsm.median().unstack("L")
        if 32 not in med or 128 not in med:
            r4a[ds] = np.nan
            continue
        r4a[ds] = float(med[128].median() / med[32].median())
    p4a = all(np.isfinite(v) and v <= 1.01 for v in r4a.values())
    # P4b: laplace/field, n = 2048: kernel (d = 32) on E93's d = 128 bundle vs E93's kernel_em trained at d = 128
    r4b = {}
    for ds in ("laplace", "field"):
        e = pd.read_csv(ROOT / "outputs" / f"hpc_E93_{ds}_d128" / "rows.csv")
        e = e[(e.arm == "kernel_em") & (e.d == 128) & (e.n == 2048)]
        ours = k[(k.dataset == ds) & (k.n == 2048) & (k.L == 128)]
        if len(ours) < 8 or len(e) < 8:
            r4b[ds] = np.nan
            continue
        r4b[ds] = float(abs(ours.dsm.median() - e.dsm.median()) / e.dsm.median())
    p4b = all(np.isfinite(v) and v < 0.005 for v in r4b.values())
    P["P4"] = (p4a and p4b, {"a_ratio_128_over_32": r4a, "b_rel_gap_to_E93_d128": r4b})
    # P5: calcium n = 16, L = 32: per dataset seed medians, kernel < transformer in >= 6 of 10
    p = gen(d).reset_index()
    c = p[(p.dataset == "calcium") & (p.n == 16) & (p.L == 32)]
    med = c.groupby("k")[["kernel", "transformer"]].median() if len(c) else pd.DataFrame()
    w5 = int((med.kernel < med.transformer).sum()) if len(med) else 0
    P["P5"] = (w5 >= 6, {"datasets_kernel_lower": w5, "of": 10})
    r = {n: paired(d, "alanine", n, 32) for n in SIZES["alanine"]}
    P["P6"] = (all(w >= 3 for w, _ in r.values()), r)
    return P


# ------------------------------------------------------------------------------------------------ descriptive

def summary(d) -> pd.DataFrame:
    g = d[d.kind == "gen"]
    if g.k.max() > 0:      # calcium: median over seeds within k first, then over k
        g = g.groupby(["dataset", "k", "n", "L", "arm"], as_index=False).median(numeric_only=True)
    cols = ["w1", "pair_sw2", "acf_err", "cross_err", "sw2", "energy", "cross_gen", "cross_ref", "var_gen", "var_ref"]
    return g.groupby(["dataset", "n", "L", "arm"])[cols].median()


def d2(d) -> pd.DataFrame:
    """The continuous-level transformer's test DSM at L = 32 against the paper's transformer, seed medians."""
    ours = d[(d.kind == "dsm") & (d.arm == "transformer") & (d.L == 32)]
    rows = []
    for ds in ("laplace", "field"):
        e = pd.read_csv(ROOT / "outputs" / f"hpc_E93_{ds}_d32" / "rows.csv")
        e = e[(e.arm == "transformer") & (e.d == 32)]
        for n in SIZES[ds]:
            rows.append((ds, n, ours[(ours.dataset == ds) & (ours.n == n)].dsm.median(), e[e.n == n].dsm.median()))
    e = pd.read_csv(ROOT / "outputs" / "hpc_E98_nets" / "nets.csv")
    e = e[(e.arm == "transformer") & (e.metric == "dsm") & (e.level == -1)]
    for n in SIZES["hairpin"]:
        rows.append(("hairpin", n, ours[(ours.dataset == "hairpin") & (ours.n == n)].dsm.median(),
                     e[e.n_req == n].value.median()))
    e = pd.read_csv(ROOT / "outputs" / "hpc_E96_nets" / "nets.csv", usecols=lambda c: c != "val_curve")
    e = e[(e.arm == "transformer") & (e.metric == "dsm") & (e.level == -1)]
    for n in SIZES["calcium"]:
        o = ours[(ours.dataset == "calcium") & (ours.n == n)].groupby("k").dsm.median().mean()
        rows.append(("calcium", n, o, e[e.n_req == n].groupby("dataset").value.median().mean()))
    e = pd.read_csv(ROOT / "outputs" / "hpc_E106_tfm" / "nets.csv", usecols=lambda c: c != "val_curve")
    e = e[(e.dataset == "alanine") & (e.arm == "tfm_rel") & (e.L == 32) & (e.metric == "dsm") & (e.level == -1)]
    for n in SIZES["alanine"]:
        rows.append(("alanine", n, ours[(ours.dataset == "alanine") & (ours.n == n)].dsm.median(),
                     e[(e.n_req == n) & (e.seed < 4)].value.median()))
    return pd.DataFrame(rows, columns=["dataset", "n", "e109_transformer", "paper_transformer"])


def d5(d) -> pd.DataFrame:
    rows = []
    for ds in ("laplace", "field"):
        e = pd.read_csv(ROOT / "outputs" / f"hpc_E93_{ds}_d128" / "rows.csv")
        e = e[e.d == 128]
        for n in SIZES[ds]:
            o = d[(d.kind == "dsm") & (d.dataset == ds) & (d.n == n) & (d.L == 128)]
            rows.append((ds, n, o[o.arm == "kernel"].dsm.median(), e[(e.arm == "kernel_em") & (e.n == n)].dsm.median(),
                         o[o.arm == "transformer"].dsm.median(), e[(e.arm == "transformer") & (e.n == n)].dsm.median(),
                         e[(e.arm == "kernel_em") & (e.n == n)].bayes.median()))
    return pd.DataFrame(rows, columns=["dataset", "n", "kernel_d32_at_128", "E93_kernel_d128", "tfm_d32_at_128",
                                       "E93_tfm_d128", "bayes_128"])


def main() -> None:
    d = load()
    failed = int(d.get("failed", pd.Series(dtype=float)).fillna(0).sum()) if "failed" in d else 0
    print(f"E109: {len(d)} rows, {d[['dataset', 'k', 'seed', 'n']].drop_duplicates().shape[0]} cells, failed {failed}")
    G1 = g1(d)
    print("\nG1 (kernel DSM at L = 32 reproduces the paper):")
    for ds, v in G1.items():
        print(f"  {ds:8s} {v['ok']}/{v['total']} within {G1_TOL[ds]:g}, worst {v['worst_rel']:.2e} -> "
              f"{'PASS' if v['passed'] else 'FAIL'}")
    G2 = g2(d)
    print("\nG2 (oracle sampler within 1.5x exact, >= 7/8):")
    for ds in ("laplace", "field"):
        for n in SIZES[ds]:
            print(f"  {ds:8s} n={n:5d} pair_sw2 {G2[(ds, n, 'pair_sw2')]}/8 sw2 {G2[(ds, n, 'sw2')]}/8 -> "
                  f"{'PASS' if G2[(ds, n, 'passed')] else 'FAIL'}")
    P = predictions(d)
    print("\nPredictions:")
    for name, (ok, detail) in P.items():
        print(f"  {name}: {'CONFIRMED' if ok else 'FALSIFIED'}  {detail}")
    OUT.mkdir(parents=True, exist_ok=True)
    s = summary(d)
    s.to_csv(OUT / "summary.csv")
    with pd.option_context("display.width", 200, "display.max_rows", 500, "display.float_format", "{:.4f}".format):
        print("\nD1 medians (pair_sw2, sw2, acf_err, cross_err):")
        print(s[["pair_sw2", "sw2", "acf_err", "cross_err", "cross_gen", "cross_ref"]].to_string())
        t2 = d2(d)
        t2.to_csv(OUT / "d2_transformer.csv", index=False)
        print("\nD2 transformer test DSM at L = 32, E109 (continuous levels) vs the paper's:\n" + t2.to_string(index=False))
        t5 = d5(d)
        t5.to_csv(OUT / "d5_length.csv", index=False)
        print("\nD5 / P4b d = 128 (E93 bundles):\n" + t5.to_string(index=False))
        dsm = d[d.kind == "dsm"].groupby(["dataset", "n", "L", "arm"]).dsm.median().unstack("arm")
        dsm.to_csv(OUT / "dsm.csv")
        print("\nDSM medians by length:\n" + dsm.to_string())


if __name__ == "__main__":
    sys.exit(main())
