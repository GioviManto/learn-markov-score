#!/usr/bin/env python
"""Read E139 (experiments/registry/E139.json): gates, P1-P7, D1-D3. Exit status 1 if a gate fails.

    PYTHONPATH=src python tools/core/read_e139.py [--dir outputs/hpc_E139]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SYN = ("gauss", "laplace", "field_T0.3", "field_T1")
N_MAIN, N_GRID = 3384, 1880


def load(d: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((d / "stacks").glob("*.json")):
        rows += json.loads(f.read_text())["rows"]
    df = pd.DataFrame(rows)
    df["ms"] = 1e3 * df["stack_seconds"] / 2400 / df["stack"]
    df["loss"] = np.where(df.dataset.isin(SYN), df.excess, df.test_dsm)
    return df


def frozen() -> pd.DataFrame:
    a = pd.read_csv(ROOT / "outputs/hpc_E98_kern/kernels.csv").assign(ds="hairpin")
    b = pd.concat([pd.read_csv(ROOT / f"outputs/hpc_E96_kern_{x}/kernels.csv") for x in "ab"])
    b["ds"] = "calcium" + b.dataset.astype(str)
    k = pd.concat([a, b])
    return k[(k.metric == "dsm") & (k.level == -1) & (k.arm == "energy")][["ds", "seed", "n_req", "value"]]


def auto(main: pd.DataFrame, by: str) -> pd.DataFrame:
    """One row per (dataset, seed, n): the family this validation number prefers, stopped by the same number."""
    d = main[main.by == by].reset_index(drop=True)
    g = d.groupby(["dataset", "seed", "n"])
    return d.loc[g.val_dsm.idxmin() if by == "dsm" else g.val_ev.idxmax()].assign(chosen=lambda x: x.family, family=f"auto-{by}")


def medians(d: pd.DataFrame) -> pd.Series:
    """Median loss over seeds per cell; a non-finite loss makes the cell infinite."""
    return d.assign(loss=d.loss.fillna(np.inf)).groupby(["dataset", "n"]).loss.median()


def close(a: pd.Series, ref: pd.Series, syn_tol: float, real_tol: float):
    """(synthetic cells within syn_tol, real cells within real_tol) of `a` against `ref`, one-sided: better is fine."""
    r = (a / ref).reindex(ref.index).fillna(np.inf)
    s = r.index.get_level_values(0).isin(SYN)
    return int((r[s] <= 1 + syn_tol).sum()), int((r[~s] <= 1 + real_tol).sum())


def judge(df: pd.DataFrame, ref: pd.DataFrame) -> dict:
    out = {}
    main, dsm = df[df.grid == "ref"], df[(df.grid == "ref") & (df.by == "dsm")]
    m = dsm[dsm.family == "energy16"].merge(ref, left_on=["dataset", "seed", "n"], right_on=["ds", "seed", "n_req"])
    rel = (m.test_dsm / m.value - 1).abs()
    out["G1"] = (len(m) == 60 and rel.median() < 5e-4 and rel.max() < 1e-2, f"{len(m)}/60 fits, median {rel.median():.1e}, largest {rel.max():.1e}")
    n_m, n_g = len(dsm), len(df[(df.grid != "ref") & (df.by == "dsm")])
    fin = np.isfinite(df.test_dsm.astype(float)).all()
    out["G2"] = (n_m == N_MAIN and n_g == N_GRID and len(df) == 2 * (n_m + n_g) and bool(fin), f"main {n_m}/{N_MAIN}, grid {n_g}/{N_GRID}, all finite {bool(fin)}")
    s = df[df.dataset.isin(SYN)]
    low = float((s.test_dsm / s.bayes_dsm.astype(float) - 1).min())
    out["G3"] = (low > -2e-3, f"lowest test DSM against the true kernel {low:+.2e}")

    fam = {f: medians(d) for f, d in dsm.groupby("family")}
    tab = pd.DataFrame(fam)
    ad, ae = medians(auto(main, "dsm")), medians(auto(main, "ev"))
    syn = tab.index.get_level_values(0).isin(SYN)
    e16 = tab["energy16"]
    k = int((ad[syn] <= e16[syn]).sum())
    out["P1"] = (k >= 12, f"auto-dsm at or below energy16 in {k}/16 synthetic cells")
    win = tab.idxmin(axis=1)
    out["P2"] = (win.nunique() >= 4, f"{win.nunique()} different winners over {len(win)} cells: {win.value_counts().to_dict()}")
    gm = float(np.exp(np.log(ae[syn] / ad[syn]).mean()))
    out["P3"] = (0.9 <= gm <= 1.1, f"geometric mean of excess(auto-ev) / excess(auto-dsm) {gm:.3f}")
    r = float(ad[("gauss", 32)] / e16[("gauss", 32)])
    out["P4"] = (r <= 0.5, f"Gaussian, n 32: auto-dsm / energy16 {r:.3f}")
    g = {p: medians(d) for p, d in df[(df.by == "dsm") & (df.family == "energy16")].groupby("grid")}
    a, b = close(g.get("u101", e16 * np.inf), e16, 0.05, 0.002)
    out["P5"] = (a >= 14 and b >= 10, f"u101: {a}/16 synthetic within 5%, {b}/12 real within 0.2%")
    a, b = close(g.get("auto", e16 * np.inf), e16, 0.10, 0.002)
    out["P6"] = (a >= 14 and b >= 10, f"auto grid: {a}/16 synthetic within 10%, {b}/12 real within 0.2%")
    lim = 1.1 * np.minimum(tab["mixture4"], e16)
    k = int((tab["tilt4x16"][syn] <= lim[syn]).sum())
    out["P7"] = (k >= 12, f"tilt4x16 within 1.1 of the better of mixture4 and energy16 in {k}/16")
    out["_tables"] = dict(families=tab.assign(**{"auto-dsm": ad, "auto-ev": ae, "best": tab.min(axis=1), "winner": win}), grids={
        f: pd.DataFrame({p: medians(d) for p, d in df[(df.by == "dsm") & (df.family == f)].groupby("grid")}) for f in ("energy16", "mixture8")},
        chosen=auto(main, "dsm").groupby(["dataset", "n"]).chosen.agg(lambda x: x.value_counts().to_dict()))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "outputs/hpc_E139"))
    a = ap.parse_args()
    df = load(Path(a.dir))
    res = judge(df, frozen())
    t = res.pop("_tables")
    for k, (ok, note) in res.items():
        print(f"{k}: {('PASS' if ok else 'FAIL') if k[0] == 'G' else ('CONFIRMED' if ok else 'FALSIFIED')} -- {note}")
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.5f}".format):
        print("\nD1 median loss by family (excess on synthetic, test DSM on real)\n", t["families"].T.to_string())
        print("\nD1 families chosen by validation DSM\n", t["chosen"].to_string())
        best = t["families"]["best"]
        print("\nD2 regret against the best family of the cell\n", pd.DataFrame({r: t["families"][r] / best - 1 for r in ("auto-dsm", "auto-ev", "energy16", "mixture8")}).to_string())
        for f, x in t["grids"].items():
            print(f"\nTraining grids, {f}\n", x.to_string())
        print("\nD3 ms per iteration and fit\n", df.groupby(["family", "grid"]).ms.median().unstack().to_string())
        print(df[df.grid == "auto"].groupby(["dataset", "n"])[["train_A", "train_N"]].median().to_string())
    return 0 if all(v[0] for k, v in res.items() if k[0] == "G") else 1


if __name__ == "__main__":
    sys.exit(main())
