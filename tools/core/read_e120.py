#!/usr/bin/env python
"""Read E120 (E117's memorization cells with the nearest-neighbour arrays) exactly as registered (E120.json).

Written on 15 Dec 2026 before any E120 output was read. Inputs: outputs/hpc_E120_{laplace,hairpin}/{csv, arrays/*.npz}
and, for G1, E117's frozen rows (outputs/hpc_E117_{laplace,hairpin}).

    PYTHONPATH=src python tools/core/read_e120.py     # prints G1, G2 and D1-D2; writes outputs/E120_read/summary.csv

G1: every mem row's f_mem, med_ratio and nn_kl equal E117's within 1e-6 absolute, in at least 30 of the 32 cells, and
    the curve rows' test_dsm within 1e-6 relative.
G2: in every npz, median(d1) / median(h1), mean(d1 < d2 / 3) and the KL of E117's rule recomputed from the arrays equal
    the row within 1e-9.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "E120_read"
CELLS = {"laplace": 32, "hairpin": 16}
ARMS = ("kernel", "window", "transformer", "mlp")
SEEDS = (0, 1, 2, 3)
KEY = ["dataset", "n", "seed", "arm"]


def kl_rule(d1, h1, bins: int = 10) -> float:
    """E117's nearest-neighbour divergence: histograms of log d1 at the pooled quantiles, counts + 0.5."""
    lg, lh = np.log(d1 + 1e-12), np.log(h1 + 1e-12)
    edges = np.quantile(np.concatenate([lg, lh]), np.linspace(0.0, 1.0, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    pg = np.histogram(lg, edges)[0] + 0.5
    ph = np.histogram(lh, edges)[0] + 0.5
    pg, ph = pg / pg.sum(), ph / ph.sum()
    return float(np.sum(pg * np.log(pg / ph)))


def rows(prefix: str) -> pd.DataFrame:
    out = []
    for ds in CELLS:
        f = ROOT / "outputs" / f"{prefix}_{ds}" / f"{ds}.csv"
        if f.exists():
            out.append(pd.read_csv(f, low_memory=False))
    if not out:
        raise SystemExit(f"no outputs/{prefix}_*/ yet")
    d = pd.concat(out, ignore_index=True)
    return d[d.apply(lambda r: CELLS.get(r.dataset) == r.n, axis=1)]


def g1(new: pd.DataFrame, old: pd.DataFrame) -> tuple[bool, list[str]]:
    bad = []
    m_new, m_old = new[new.kind == "mem"], old[old.kind == "mem"]
    j = m_new.merge(m_old, on=KEY + ["which"], suffixes=("", "_e117"))
    for _, r in j.iterrows():
        diffs = {c: abs(r[c] - r[c + "_e117"]) for c in ("f_mem", "med_ratio", "nn_kl")}
        if not all(np.isfinite(v) and v <= 1e-6 for v in diffs.values()):
            bad.append(f"{r.dataset} s{r.seed} {r.arm} {r.which}: " + ", ".join(f"{k} {v:.2e}" for k, v in diffs.items()))
    c_new, c_old = new[new.kind == "curve"], old[old.kind == "curve"]
    jc = c_new.merge(c_old, on=KEY + ["step"], suffixes=("", "_e117"))
    rel = (jc.test_dsm - jc.test_dsm_e117).abs() / jc.test_dsm_e117.abs()
    curve_bad = jc[~(rel <= 1e-6)][KEY].drop_duplicates()
    cells_bad = {tuple(b.split(":")[0].split()[:3]) for b in bad} | {
        (r.dataset, f"s{r.seed}", r.arm) for _, r in curve_bad.iterrows()}
    n_cells = len(new[new.kind == "fit"][KEY].drop_duplicates())
    ok = (n_cells == 32) and (n_cells - len(cells_bad) >= 30)
    msgs = bad + [f"curve {r.dataset} s{r.seed} {r.arm}: test_dsm differs" for _, r in curve_bad.iterrows()]
    print(f"G1 {'PASS' if ok else 'FAIL'}: {n_cells} cells, {n_cells - len(cells_bad)} reproduce E117 "
          f"({len(j)} mem rows and {len(jc)} curve rows compared; max curve rel diff {rel.max():.1e})")
    return ok, msgs


def g2(new: pd.DataFrame) -> tuple[bool, list[dict]]:
    bad, summ = [], []
    for (ds, n, seed, arm), _ in new[new.kind == "fit"].groupby(KEY):
        z = np.load(ROOT / "outputs" / f"hpc_E120_{ds}" / "arrays" / f"{ds}_n{n}_s{seed}_{arm}.npz")
        for which in ("selected", "last"):
            if f"{which}_d1" not in z.files:
                continue
            d1, d2, h1 = z[f"{which}_d1"], z[f"{which}_d2"], z[f"{which}_h1"]
            r = new[(new.kind == "mem") & (new.dataset == ds) & (new.seed == seed) & (new.arm == arm)
                    & (new.which == which)].iloc[0]
            got = dict(f_mem=float(np.mean(d1 < d2 / 3.0)), med_ratio=float(np.median(d1) / np.median(h1)),
                       nn_kl=kl_rule(d1, h1))
            if any(abs(got[k] - r[k]) > 1e-9 for k in got):
                bad.append(f"{ds} s{seed} {arm} {which}")
            summ.append(dict(dataset=ds, n=n, seed=seed, arm=arm, which=which, step=int(z[f"{which}_step"]), **got,
                             med_d1_site=float(np.median(d1) / np.sqrt(32)), med_h1_site=float(np.median(h1) / np.sqrt(32))))
    print(f"G2 {'PASS' if not bad else 'FAIL'}: {len(summ)} checkpoints recomputed from the arrays"
          + (f"; mismatches: {bad}" if bad else ""))
    return not bad, summ


DYN = {"laplace": ["hpc_E120_dyn_laplace/laplace_dyn.csv"],
       "hairpin": ["hpc_E120_dyn_hairpin_k/hairpin_dyn.csv", "hpc_E120_dyn_hairpin_nets/hairpin_dyn.csv"]}


def dyn_rows() -> pd.DataFrame:
    fs = [ROOT / "outputs" / f for v in DYN.values() for f in v if (ROOT / "outputs" / f).exists()]
    return pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def g3(dyn: pd.DataFrame, new: pd.DataFrame) -> bool:
    """The every-checkpoint part's selected and last rows equal the two-checkpoint part's (same rng tags)."""
    a = dyn[(dyn.kind == "mem") & dyn.which.isin(["selected", "last"])]
    j = a.merge(new[new.kind == "mem"], on=KEY + ["which"], suffixes=("", "_two"))
    diff = max((j[c] - j[c + "_two"]).abs().max() for c in ("f_mem", "med_ratio", "nn_kl")) if len(j) else np.nan
    ok = len(j) == 64 and diff <= 1e-9
    print(f"G3 {'PASS' if ok else 'FAIL' if len(j) == 64 else 'INCOMPLETE'}: {len(j)}/64 rows compared, "
          f"max diff {diff:.1e}")
    return ok


def d3(dyn: pd.DataFrame) -> None:
    """B.4's curve: seed-median NN divergence per checkpoint and arm; the floor (perfect generator) on laplace."""
    m = dyn[(dyn.kind == "mem") & (dyn.failed != 1)].drop_duplicates(KEY[:4] + ["step"])
    for ds, g in m.groupby("dataset"):
        print(f"\nD3 {ds}: seed-median nearest-neighbour divergence over training (test DSM beside it)")
        t = g.pivot_table(index="step", columns="arm", values="nn_kl", aggfunc="median")
        c = dyn[(dyn.kind == "curve") & (dyn.dataset == ds)].pivot_table(index="step", columns="arm",
                                                                         values="test_dsm", aggfunc="median")
        print(t.join(c, rsuffix="_dsm").round(3).to_string())
        f = dyn[(dyn.kind == "floor") & (dyn.dataset == ds)]
        if len(f):
            print(f"   floor (perfect generator, {len(f)} draws): median {f.nn_kl.median():.3f}, "
                  f"5-95% [{f.nn_kl.quantile(.05):.3f}, {f.nn_kl.quantile(.95):.3f}]")
    out = m.groupby(["dataset", "arm", "step"]).nn_kl.median().reset_index()
    out.to_csv(OUT / "dynamics.csv", index=False)


def main() -> int:
    new = rows("hpc_E120")
    old = rows("hpc_E117")
    ok1, msgs = g1(new, old)
    for m in msgs[:20]:
        print("   ", m)
    ok2, summ = g2(new)
    s = pd.DataFrame(summ)
    OUT.mkdir(parents=True, exist_ok=True)
    s.to_csv(OUT / "summary.csv", index=False)
    print("\nD1-D2: medians over seeds (distance per site = d1 / sqrt(32))")
    g = s.groupby(["dataset", "arm", "which"]).agg(copies=("f_mem", "median"), ratio=("med_ratio", "median"),
                                                     nn_kl=("nn_kl", "median"), d1_site=("med_d1_site", "median"),
                                                     h1_site=("med_h1_site", "median"), seeds=("seed", "nunique"))
    print(g.round(3).to_string())
    dyn = dyn_rows()
    ok3 = g3(dyn, new) if len(dyn) else False
    if len(dyn):
        d3(dyn)
    return 0 if (ok1 and ok2 and ok3) else 1


if __name__ == "__main__":
    sys.exit(main())
