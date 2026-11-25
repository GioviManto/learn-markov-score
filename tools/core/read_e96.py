#!/usr/bin/env python
"""Read E96 (real calcium imaging, the paper's model set at n = 16 ... 512) against experiments/registry/E96.json.

    python tools/core/read_e96.py

Inputs: outputs/hpc_E96_{kern_a,kern_b,nets,ref} (kernels.csv, nets.csv, ref.csv); E88's frozen outputs for G1. Written on
25 Nov 2026 BEFORE any E96 output existed (only the laptop pilot cell of the registry amendment had been computed).
Conventions fixed here:
  * a fit's test DSM loss is its level = -1 row; n is the requested size n_req; seed means over seeds 0-3; a FAILED or missing
    cell makes that seed mean NaN, and a comparison with a NaN side counts AGAINST the prediction;
  * G1: seeds 0 and 1, n = 256, arms energy and window: n_train equal to E88's and |E96 - E88| / E88 <= 5e-2 in every cell,
    median <= 1e-2 (E88's FAILED cells excluded); G2: every (dataset, seed, n, arm) cell present and not FAILED (reported;
    missing cells already count against the predictions through the NaN rule);
  * P1: at n = 32 energy below each of mlp, window, transformer, bigru in >= 7 of 10 datasets;
    P2: at n = 512 bigru below energy in >= 7 of 10;  P3: at n = 512 energy below free4 in >= 7 of 10;
    P4: at every n energy below mlp in >= 8 of 10.
Descriptive: D1 the seed-mean table per dataset; D2 median over datasets of loss / lmmse loss per arm and n; D3 the number of
datasets in which each arm is lowest, per n; D4 median spike correlation of the kernels per n, with E88's baselines.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from _jgb_review import ROOT, verdict

DATASETS = tuple(range(1, 11))
SEEDS = (0, 1, 2, 3)
SIZES = (16, 32, 64, 128, 256, 512)
KERNELS = ("free4", "energy")
NETS = ("mlp", "window", "transformer", "bigru")
ARMS = KERNELS + NETS


def load():
    o = ROOT / "outputs"
    k = pd.concat([pd.read_csv(o / f"hpc_E96_kern_{p}" / "kernels.csv") for p in ("a", "b")], ignore_index=True)
    k["failed"] = k["failed"].fillna(0).astype(int) if "failed" in k else 0
    n = pd.read_csv(o / "hpc_E96_nets" / "nets.csv")
    r = pd.read_csv(o / "hpc_E96_ref" / "ref.csv")
    return k, n, r


def table(k, n):
    """One value per (dataset, seed, n_req, arm): the level -1 DSM row; FAILED kernel cells are absent (NaN)."""
    kk = k[(k.metric == "dsm") & (k.level == -1) & (k.failed == 0)]
    nn = n[(n.metric == "dsm") & (n.level == -1)]
    d = pd.concat([kk, nn], ignore_index=True)[["dataset", "seed", "n_req", "arm", "value", "n_train"]]
    return d.drop_duplicates(["dataset", "seed", "n_req", "arm"], keep="last").set_index(["dataset", "seed", "n_req", "arm"])


def seed_mean(t, ds, n, arm):
    v = [t.value.get((ds, s, n, arm), np.nan) for s in SEEDS]
    return float(np.mean(v)) if np.all(np.isfinite(v)) else float("nan")


def below(a, b):
    return bool(np.isfinite(a) and np.isfinite(b) and a < b)


def gate1(t):
    o = ROOT / "outputs"
    k88 = pd.concat([pd.read_csv(o / f"hpc_E88_kern_{p}2" / "kernels.csv") for p in ("a", "b")], ignore_index=True)
    k88["failed"] = k88["failed"].fillna(0).astype(int)
    n88 = pd.read_csv(o / "hpc_E88_nets2" / "nets.csv")
    e88 = pd.concat([k88[(k88.metric == "dsm") & (k88.level == -1) & (k88.failed == 0) & (k88.arm == "energy")],
                     n88[(n88.metric == "dsm") & (n88.level == -1) & (n88.arm == "window")]], ignore_index=True)
    e88 = e88[(e88.n_req == 256) & e88.seed.isin([0, 1])].drop_duplicates(["dataset", "seed", "arm"])
    rel, bad = [], []
    for _, r in e88.iterrows():
        key = (r.dataset, r.seed, 256, r.arm)
        if key not in t.index:
            bad.append((key, "missing")); rel.append(np.inf); continue
        v, ntr = t.loc[key, "value"], t.loc[key, "n_train"]
        x = abs(v - r.value) / r.value
        rel.append(x)
        if int(ntr) != int(r.n_train) or x > 5e-2:
            bad.append((key, f"n_train {int(ntr)} vs {int(r.n_train)}, rel {x:.2e}"))
    rel = np.array(rel)
    ok = len(rel) > 0 and not bad and float(np.median(rel)) <= 1e-2
    print(f"  G1 reproduction of E88 ({len(rel)} cells: energy, window, n = 256, seeds 0-1): median rel {np.median(rel):.1e}, "
          f"max {np.max(rel):.1e}, off {bad[:5]} -> {'ok' if ok else 'FAIL'}")
    return ok


def main() -> int:
    k, n, r = load()
    t = table(k, n)
    print("E96 gates")
    ok1 = gate1(t)
    want = [(ds, s, nn, a) for ds in DATASETS for s in SEEDS for nn in SIZES for a in ARMS]
    missing = [c for c in want if c not in t.index]
    failed = int(((k.metric == "failed") | (k.failed == 1)).sum())
    print(f"  G2 coverage: {len(want) - len(missing)}/{len(want)} cells present, {failed} FAILED kernel rows; "
          f"missing (first 5): {missing[:5]} -> {'ok' if not missing else 'INCOMPLETE (counts against)'}")
    print("E96 predictions")
    p1 = [ds for ds in DATASETS if all(below(seed_mean(t, ds, 32, "energy"), seed_mean(t, ds, 32, a)) for a in NETS)]
    verdict("P1", len(p1) >= 7, f"energy below every network at n = 32 in {len(p1)}/10 datasets {p1}")
    p2 = [ds for ds in DATASETS if below(seed_mean(t, ds, 512, "bigru"), seed_mean(t, ds, 512, "energy"))]
    verdict("P2", len(p2) >= 7, f"bigru below energy at n = 512 in {len(p2)}/10 datasets {p2}")
    p3 = [ds for ds in DATASETS if below(seed_mean(t, ds, 512, "energy"), seed_mean(t, ds, 512, "free4"))]
    verdict("P3", len(p3) >= 7, f"energy below free4 at n = 512 in {len(p3)}/10 datasets {p3}")
    p4 = {nn: sum(below(seed_mean(t, ds, nn, "energy"), seed_mean(t, ds, nn, "mlp")) for ds in DATASETS) for nn in SIZES}
    verdict("P4", all(v >= 8 for v in p4.values()), f"energy below mlp, datasets per n: {p4}")
    print(f"\n(gates {'passed' if ok1 else 'NOT passed'}: verdicts stand only if G1 passed)")

    ref = r[(r.metric == "dsm") & (r.level == -1)].groupby("dataset").value.mean().reindex(DATASETS)
    print("\nD1 test DSM loss, seed means (rows dataset; columns n / arm); lmmse in the last column")
    d1 = pd.DataFrame({(nn, a): [seed_mean(t, ds, nn, a) for ds in DATASETS] for nn in SIZES for a in ARMS},
                      index=pd.Index(DATASETS, name="dataset"))
    with pd.option_context("display.width", 250, "display.max_columns", 80):
        for nn in SIZES:
            print(f"n = {nn}")
            print(d1[nn].assign(lmmse=ref.values).to_string(float_format=lambda v: f"{v:.4f}"))
    print("\nD2 median over datasets of loss / lmmse loss")
    d2 = pd.DataFrame({a: [float(np.nanmedian(d1[(nn, a)].values / ref.values)) for nn in SIZES] for a in ARMS},
                      index=pd.Index(SIZES, name="n"))
    print(d2.to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nD3 datasets in which each arm is lowest")
    for nn in SIZES:
        best = d1[nn].dropna(how="all").idxmin(axis=1)   # a dataset with no value at this n is left out
        print(f"  n = {nn}: " + ", ".join(f"{a} {int((best == a).sum())}" for a in ARMS))
    sp = k[(k.metric == "spike_corr")].groupby(["arm", "n_req"]).value.median().unstack()
    print("\nD4 median spike correlation of the kernels (all test neurons, seeds 0-3)")
    print(sp.to_string(float_format=lambda v: f"{v:.3f}"))
    b = pd.read_csv(ROOT / "outputs" / "hpc_E88_base2" / "baselines.csv")
    print("  E88 baselines (seeds 0-1): " + ", ".join(f"{a} {b[b.arm == a].value.median():.3f}" for a in ("raw", "oasis")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
