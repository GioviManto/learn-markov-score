#!/usr/bin/env python
"""Read E122 (sample-split and U-turn tests, Garnier-Brun et al. 2026 App. A.2-A.3, B.4) exactly as registered.

Written on 16 Dec 2026 before any E122 output existed. Inputs: outputs/hpc_E122_{laplace,hairpin}_{k,nets}/*.csv and
arrays/*.npz; E117's frozen rows for G1.

    PYTHONPATH=src python tools/core/read_e122.py     # prints G1, G2, P1-P4; writes outputs/E122_read/*.csv

G1: model A's curve rows (test_dsm) equal E117's within 1e-6 relative in >= 90% of the (dataset, n, seed, arm) cells.
G2: laplace, the exact sampler's U-turn distance, training windows over held-out, in [0.8, 1.25] for every (n, seed, t).
P1: laplace n = 32, last checkpoint: seed-median sample cs_ab of the kernel > that of the MLP and > the transformer's.
P2: kernel, laplace: seed-median sample cs_ab >= 0.9 at every n and every checkpoint >= the selected one.
P3: laplace, MLP and transformer, last checkpoint: seed-median sample cs_ab at n = 2048 > at n = 32.
P4: U-turns, laplace n = 32, last checkpoint, t/T = 0.25: the MLP's seed-median ratio train/held-out < 0.8; the
    kernel's in [0.8, 1.25].
A missing cell counts against the prediction it belongs to.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "E122_read"
SIZES = {"laplace": (32, 128, 512, 2048), "hairpin": (16, 64)}
ARMS = ("kernel", "window", "transformer", "mlp")
SEEDS = (0, 1, 2, 3)
KEY = ["dataset", "n", "seed", "arm"]
DIRS = {"hpc_E122_laplace_k": "laplace.csv", "hpc_E122_laplace_nets": "laplace.csv",
        "hpc_E122_hairpin_k": "hairpin.csv", "hpc_E122_hairpin_nets": "hairpin.csv"}
T_UT = 0.75                                     # t/T = 0.25


def load() -> pd.DataFrame:
    out = [pd.read_csv(ROOT / "outputs" / d / f, low_memory=False) for d, f in DIRS.items()
           if (ROOT / "outputs" / d / f).exists()]
    if not out:
        raise SystemExit("no E122 outputs yet")
    return pd.concat(out, ignore_index=True)


def g1(d: pd.DataFrame) -> bool:
    old = pd.concat([pd.read_csv(ROOT / "outputs" / f"hpc_E117_{ds}" / f"{ds}.csv", low_memory=False)
                     for ds in SIZES], ignore_index=True)
    j = d[d.kind == "curve"].merge(old[old.kind == "curve"], on=KEY + ["step"], suffixes=("", "_e117"))
    rel = (j.test_dsm - j.test_dsm_e117).abs() / j.test_dsm_e117.abs()
    ok = (rel <= 1e-6).groupby([j[k] for k in KEY]).all()
    n_cells = sum(len(v) for v in SIZES.values()) * len(SEEDS) * len(ARMS)
    print(f"G1: {int(ok.sum())}/{n_cells} cells reproduce E117's curve -> {'PASS' if ok.sum() >= 0.9 * n_cells else 'FAIL'}")
    return ok.sum() >= 0.9 * n_cells


def uturn_table(d: pd.DataFrame) -> pd.DataFrame:
    u = d[(d.kind == "uturn") & (d.failed != 1)]
    p = u.pivot_table(index=KEY + ["which", "t"], columns="set", values="dist").reset_index()
    p["ratio"] = p["train"] / p["test"]
    return p


def g2(ut: pd.DataFrame) -> bool:
    o = ut[(ut.dataset == "laplace") & (ut.arm == "oracle")]
    bad = o[(o.ratio < 0.8) | (o.ratio > 1.25)]
    n_exp = len(SIZES["laplace"]) * len(SEEDS) * 3
    ok = len(o) == n_exp and bad.empty
    print(f"G2: oracle U-turn train/held-out ratio in [0.8, 1.25] in {len(o) - len(bad)}/{n_exp} -> "
          f"{'PASS' if ok else 'FAIL'}" + (f"\n{bad[KEY + ['t', 'ratio']].to_string()}" if len(bad) else ""))
    return ok


def ratio_to_oracle() -> pd.DataFrame:
    out = []
    arr = {d: ROOT / "outputs" / d / "arrays" for d in DIRS if "laplace" in d}
    orc = {}
    for f in arr["hpc_E122_laplace_k"].glob("laplace_n*_kernel.npz") if arr["hpc_E122_laplace_k"].exists() else []:
        z = np.load(f)
        n, s = (int(x[1:]) for x in f.stem.split("_")[1:3])
        orc[(n, s)] = {k[len("uturn_oracle_"):]: z[k] for k in z.files if k.startswith("uturn_oracle_")}
    for dr in arr.values():
        if not dr.exists():
            continue
        for f in dr.glob("laplace_n*_s*_*.npz"):
            parts = f.stem.split("_")
            n, s, arm = int(parts[1][1:]), int(parts[2][1:]), parts[3]
            z = np.load(f)
            for k in z.files:
                if not k.startswith("uturn_") or k.startswith("uturn_oracle_"):
                    continue
                which, rest = k[len("uturn_"):].split("_", 1)
                o = orc.get((n, s), {}).get(rest)
                if o is not None:
                    st, t = rest.split("_t")
                    out.append(dict(n=n, seed=s, arm=arm, which=which, set=st, t=float(t),
                                    ratio_to_oracle=float(np.mean(z[k] / o))))
    return pd.DataFrame(out)


def med_sample(d: pd.DataFrame) -> pd.DataFrame:
    s = d[(d.kind == "sample") & (d.failed != 1)]
    return s.groupby(["dataset", "n", "arm", "step"])[["cs_ab", "cs_shuf", "rms_ab"]].median().reset_index()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    g1(d)
    ut = uturn_table(d)
    ut.to_csv(OUT / "uturn.csv", index=False)
    g2(ut)
    ms = med_sample(d)
    ms.to_csv(OUT / "sample_cs.csv", index=False)
    sc = d[(d.kind == "score") & (d.failed != 1)].groupby(["dataset", "n", "arm", "step", "t", "set"])[
        [c for c in ("cs_ab", "cs_a_or") if c in d]].median().reset_index()
    sc.to_csv(OUT / "score_cs.csv", index=False)
    fit = d[d.kind == "fit"].groupby(["dataset", "n", "arm"])[["selected", "last"]].agg(lambda x: x.mode().iloc[0])

    def cs_at(n, arm, which):
        """Seed-median sample cs_ab at each seed's own selected/last checkpoint."""
        s = d[(d.kind == "sample") & (d.dataset == "laplace") & (d.n == n) & (d.arm == arm) & (d.failed != 1)]
        f = d[(d.kind == "fit") & (d.dataset == "laplace") & (d.n == n) & (d.arm == arm)].set_index("seed")[which]
        v = [s[(s.seed == sd) & (s.step == f.get(sd, np.nan))].cs_ab for sd in SEEDS]
        v = [float(x.iloc[0]) for x in v if len(x)]
        return float(np.median(v)) if len(v) == len(SEEDS) else np.nan

    k, m_, t_ = cs_at(32, "kernel", "last"), cs_at(32, "mlp", "last"), cs_at(32, "transformer", "last")
    p1 = np.isfinite([k, m_, t_]).all() and k > m_ and k > t_
    print(f"P1: n32 last cs_ab kernel {k:.3f} mlp {m_:.3f} transformer {t_:.3f} -> {'CONFIRMED' if p1 else 'FALSIFIED'}")

    ok2 = True
    for n in SIZES["laplace"]:
        s = d[(d.kind == "sample") & (d.dataset == "laplace") & (d.n == n) & (d.arm == "kernel") & (d.failed != 1)]
        f = d[(d.kind == "fit") & (d.dataset == "laplace") & (d.n == n) & (d.arm == "kernel")].set_index("seed")
        if len(f) < len(SEEDS):
            ok2 = False
            print(f"P2 n{n}: missing seeds")
            continue
        keep = s[s.apply(lambda r: r.step >= f.selected.get(r.seed, np.inf), axis=1)]
        med = keep.groupby("step").cs_ab.median()
        good = len(med) > 0 and (med >= 0.9).all()
        print(f"P2 n{n}: min seed-median kernel cs_ab from selected on {med.min() if len(med) else np.nan:.3f} -> "
              f"{'ok' if good else 'no'}")
        ok2 &= bool(good)
    print("P2:", "CONFIRMED" if ok2 else "FALSIFIED")

    ok3 = True
    for arm in ("mlp", "transformer"):
        a, b = cs_at(32, arm, "last"), cs_at(2048, arm, "last")
        good = np.isfinite([a, b]).all() and b > a
        print(f"P3 {arm}: last cs_ab n32 {a:.3f} n2048 {b:.3f} -> {'ok' if good else 'no'}")
        ok3 &= bool(good)
    print("P3:", "CONFIRMED" if ok3 else "FALSIFIED")

    u = ut[(ut.dataset == "laplace") & (ut.n == 32) & (ut.which == "last") & np.isclose(ut.t, T_UT)]
    rm = u.groupby("arm").ratio.agg(["median", "count"])
    mm = rm["median"].get("mlp", np.nan) if rm["count"].get("mlp", 0) == len(SEEDS) else np.nan
    kk = rm["median"].get("kernel", np.nan) if rm["count"].get("kernel", 0) == len(SEEDS) else np.nan
    p4 = np.isfinite([mm, kk]).all() and mm < 0.8 and 0.8 <= kk <= 1.25
    print(f"P4: U-turn train/held-out ratio, n32 last t/T 0.25: mlp {mm:.3f} kernel {kk:.3f} -> "
          f"{'CONFIRMED' if p4 else 'FALSIFIED'}")

    r = ratio_to_oracle()
    if len(r):
        r.to_csv(OUT / "uturn_ratio_to_oracle.csv", index=False)
        print("D2: U-turn distance / exact sampler's (seed medians)\n",
              r.groupby(["n", "arm", "which", "set", "t"]).ratio_to_oracle.median().unstack("set").to_string())
    print("D1: sample cs_ab at the last checkpoint (seed medians)\n",
          ms.loc[ms.groupby(["dataset", "n", "arm"]).step.idxmax()].pivot_table(
              index=["dataset", "n"], columns="arm", values="cs_ab").to_string())
    fit.to_csv(OUT / "selected_last.csv")


if __name__ == "__main__":
    main()
