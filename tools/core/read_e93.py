#!/usr/bin/env python
"""Read E93 (alpha = n/d scaling, one protocol for every arm) against experiments/registry/E93.json.

    python tools/core/read_e93.py

Written 23 Nov 2026 before any E93 number was read (only the 22 Nov probe and pilot, disclosed in the registry, were seen).
Order of the read, as registered: D4 first, then the predictions.

  coverage  per merged output (outputs/hpc_E93_<chain>_d<d>[_n32768]/rows.csv): seeds, arms, n, failed rows
  D4        d = 32 against the frozen runs at the same n, as ratios of seed medians of the excess:
            kernel_clean / E58 energy_h16, kernel_em / E56(+E86) energy (Laplace) or E55 em_energy (field),
            mixture_em / E02a(+E86) or E33 mixture (rescored), mlp and window / E58, transformer / E87 (Laplace) or E85
            (field), lmmse / E58 lmmse; the Bayes loss of both
  P1-P5     read only when every d in (16, 32, 64, 128) is present for both chains; before that each is PENDING and
            the d = 32 part is printed as description, not as a verdict
Conventions fixed here: medians over the seeds present; a cell is (chain, d, n); a failed or missing row counts against
a prediction that needs it; "below" is strict.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "paper_figs"))
sys.path.insert(0, str(ROOT / "tools" / "paper_figs" / "thesis"))
sys.path.insert(0, str(ROOT))
DS = (16, 32, 64, 128)
NETS = ("mlp", "window", "transformer")
FROZEN_KEY = {"kernel_clean": "nk_clean", "kernel_em": "nk", "mixture_em": "mix", "mlp": "mlp", "window": "cnn",
              "transformer": "transformer", "lmmse": "lin"}


def load() -> pd.DataFrame:
    fs = sorted(glob.glob(str(ROOT / "outputs" / "hpc_E93_*" / "rows.csv")))
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()
    d["failed"] = d["failed"].fillna(0).astype(int)
    return d


def med(d, chain, dd, arm, col="excess"):
    x = d[(d.dataset == chain) & (d.d == dd) & (d.arm == arm) & (d.failed == 0)]
    return x.groupby("n")[col].median()


def coverage(d):
    print("coverage:")
    for (chain, dd), g in d.groupby(["dataset", "d"]):
        print(f"  {chain:7s} d={dd:<4d} seeds {sorted(g.seed.unique())} n {sorted(g.n.unique())} arms {len(g.arm.unique())} "
              f"rows {len(g)} failed {int(g.failed.sum())}")


def d4(d):
    import make_paper_figures as ctx
    import figs_v5 as v5
    lap, fld = v5.results_series(ctx)
    print("\nD4  d = 32 against the frozen runs: ratio of seed medians E93 / frozen (excess DSM loss)")
    for chain, fr in (("laplace", lap), ("field", fld)):
        rows = []
        for arm, key in FROZEN_KEY.items():
            e = med(d, chain, 32, arm)
            f = fr.get(key)
            if f is None or e.empty:
                continue
            for n in e.index:
                fv = float(f.median()) if key == "lin" else (float(f[n]) if n in f.index else np.nan)
                rows.append((arm, n, float(e[n]), fv, float(e[n]) / fv if np.isfinite(fv) and fv > 0 else np.nan))
        t = pd.DataFrame(rows, columns=["arm", "n", "E93", "frozen", "ratio"]).pivot(index="arm", columns="n", values="ratio")
        b93 = float(med(d, chain, 32, "lmmse", "bayes").median())
        bfr = float(fr["bayes"].median())
        print(f"  {chain}: Bayes loss E93 {b93:.4f} (test bundle 512) vs frozen {bfr:.4f} (2048)")
        print(t.to_string(float_format=lambda v: f"{v:.2f}"))


def table32(d):
    print("\nd = 32: median excess DSM loss by arm and n (description, not a verdict)")
    for chain in ("laplace", "field"):
        g = d[(d.dataset == chain) & (d.d == 32) & (d.failed == 0)]
        if g.empty:
            continue
        t = g.groupby(["arm", "n"]).excess.median().unstack()
        print(f"  {chain}\n{t.to_string(float_format=lambda v: f'{v:.2e}')}")
        for n in sorted(g.n.unique()):
            if n < 128:
                continue
            c = float(med(d, chain, 32, "kernel_clean").get(n, np.nan))
            e = float(med(d, chain, 32, "kernel_em").get(n, np.nan))
            nets = {a: float(med(d, chain, 32, a).get(n, np.nan)) for a in NETS}
            best = min(nets, key=nets.get)
            print(f"    n={n:<5d} best network {best} {nets[best]:.2e}; kernel_clean below every network: "
                  f"{all(c < v for v in nets.values())}; kernel_em below every network: {all(e < v for v in nets.values())}")


def predictions(d):
    have = {(c, dd) for c, dd in d[["dataset", "d"]].drop_duplicates().itertuples(index=False)}
    need = {(c, dd) for c in ("laplace", "field") for dd in DS}
    missing = sorted(need - have)
    if missing:
        print(f"\nP1-P5: PENDING -- missing (chain, d): {missing}")
        return
    res = {}
    for chain in ("laplace", "field"):
        m = [float(med(d, chain, dd, "mlp").get(512, np.nan)) for dd in DS]
        res[f"P1 {chain}"] = all(a < b for a, b in zip(m, m[1:]))
        k = [float(med(d, chain, dd, "kernel_clean").get(512, np.nan)) for dd in DS]
        res[f"P2 {chain}"] = k[-1] <= 1.2 * k[0]
        ok = True
        for dd in DS:
            for n in (128, 512, 2048, 8192):
                c = float(med(d, chain, dd, "kernel_clean").get(n, np.nan))
                ok &= all(c < float(med(d, chain, dd, a).get(n, np.nan)) for a in NETS)
        res[f"P3 {chain}"] = ok
        ok4 = True
        r = {}
        for dd in DS:
            e = float(med(d, chain, dd, "kernel_em").get(2048, np.nan))
            nets = [float(med(d, chain, dd, a).get(2048, np.nan)) for a in NETS]
            ok4 &= all(e < v for v in nets)
            r[dd] = min(nets) / e
        res[f"P4 {chain}"] = ok4
        res[f"P5 {chain}"] = r[128] > r[16]
        print(f"  {chain}: MLP@512 {m}; clean kernel@512 {k}; best net / EM kernel @2048 {r}")
    for p, v in res.items():
        print(f"{p}: {'CONFIRMED' if v else 'FALSIFIED'}")


def main() -> int:
    d = load()
    if d.empty:
        print("no merged E93 output found"); return 1
    coverage(d)
    d4(d)
    table32(d)
    predictions(d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
