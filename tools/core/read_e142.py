#!/usr/bin/env python
"""Read E142 (experiments/registry/E142.json): gates, P1-P6, the table. Exit status 1 if a gate fails.

    python tools/core/read_e142.py [--dir outputs/hpc_E142]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FIRST, SECOND, N_PROBLEMS = ("gauss", "laplace", "field_T0.3"), ("gauss2", "laplace2"), 144


def load(d: Path) -> pd.DataFrame:
    return pd.DataFrame([json.loads(f.read_text()) for f in sorted((d / "problems").glob("*.json"))]).drop(columns="report")


def judge(df: pd.DataFrame) -> dict:
    one, two, dna = df[df.dataset.isin(FIRST)], df[df.dataset.isin(SECOND)], df[df.dataset == "hairpin"]
    fin = bool(np.isfinite(df[["dsm_first", "dsm_second", "gain_per_site"]].astype(float)).all().all())
    v = {"G1": (len(df) == N_PROBLEMS and fin, f"{len(df)}/{N_PROBLEMS} problems, all finite {fin}")}
    s = df[df.dataset != "hairpin"]
    low = float((s[["dsm_first", "dsm_second"]].astype(float).min(axis=1) / s.dsm_true.astype(float) - 1).min())
    v["G2"] = (low > -2e-3, f"lowest test DSM against the true kernel {low:+.1e}")
    k = int((one.order == 1).sum())
    v["P1"] = (k >= 65, f"first-order chains called first order in {k}/72")
    big, small = two[two.n >= 128], two[two.n == 32]
    k = int((big.order == 2).sum())
    v["P2"] = (k >= 29, f"second-order chains called second order in {k}/32 at n >= 128")
    k = int((small.order == 2).sum())
    v["P3"] = (4 <= k <= 13, f"second-order chains called second order in {k}/16 at n = 32")
    q = two[two.n == 512].groupby("dataset")[["excess_first", "excess_second"]].median()
    q = (q.excess_second / q.excess_first).reindex(list(SECOND)).fillna(np.inf)
    v["P4"] = (bool((q <= 0.5).all()), "second-order chains, n = 512, median excess of second over first: " + ", ".join(f"{a} {b:.2f}" for a, b in q.items()))
    o = one[one.n >= 128]
    r = (o.dsm_second.astype(float) / o.dsm_first.astype(float) - 1)
    v["P5"] = (len(r) == 48 and float(r.median()) < 1e-3 and float(r.max()) < 1e-2, f"first-order chains, n >= 128, DSM of second over first: median {r.median():+.1e}, largest {r.max():+.1e}")
    k = int((dna.order == 1).sum())
    v["P6"] = (k >= 18, f"hairpin called first order in {k}/24")
    v["_tables"] = {"by cell": df.assign(is2=df.order == 2).groupby(["dataset", "n"]).agg(
        second_order=("is2", "sum"), fits=("is2", "size"), gain=("gain_per_site", "median"), se=("se", "median"), dsm_first=("dsm_first", "median"),
        dsm_second=("dsm_second", "median"), dsm_true=("dsm_true", "median"), excess_first=("excess_first", "median"),
        excess_second=("excess_second", "median"), points=("points", "median"), seconds=("seconds", "median"))}
    return v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "outputs/hpc_E142"))
    v = judge(load(Path(ap.parse_args().dir)))
    pd.set_option("display.width", 220, "display.max_columns", 30)
    for k, t in v.pop("_tables").items():
        print(f"\n{k}\n{t.to_string()}")
    print()
    for k, (ok, msg) in v.items():
        print(f"{k}: {('PASS' if ok else 'FAIL') if k[0] == 'G' else 'CONFIRMED' if ok else 'FALSIFIED'}  {msg}")
    return int(not (v["G1"][0] and v["G2"][0]))


if __name__ == "__main__":
    raise SystemExit(main())
