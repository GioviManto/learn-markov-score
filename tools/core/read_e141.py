#!/usr/bin/env python
"""Read E141 (experiments/registry/E141.json): gates, P1-P5, D1-D3. Exit status 1 if a gate fails.

    PYTHONPATH=src python tools/core/read_e141.py [--dir outputs/hpc_E141 --e139 outputs/hpc_E139]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import read_e139 as r139  # noqa: E402

ROOT = r139.ROOT
SYN, N_PROBLEMS, HAND_POINTS = r139.SYN, 188, {True: 561, False: 401}


def load(d: Path) -> pd.DataFrame:
    df = pd.DataFrame([json.loads(f.read_text()) for f in sorted((d / "problems").glob("*.json"))])
    df["loss"] = np.where(df.dataset.isin(SYN), df.excess_own, df.test_dsm_own)
    return df


def judge(df: pd.DataFrame, e139: pd.DataFrame) -> dict:
    out = {}
    fin = bool(np.isfinite(df.loss.astype(float)).all())
    out["G1"] = (len(df) == N_PROBLEMS and fin, f"{len(df)}/{N_PROBLEMS} problems, all finite {fin}")
    gap = (df.test_dsm_own / df.test_dsm_ref - 1).abs()
    out["G2"] = (float((gap < 2e-3).mean()) >= 0.95, f"own grid within 0.2% of the paper's grid in {(gap < 2e-3).mean():.1%} of fits, largest gap {gap.max():.1e}")
    ref = e139[e139.grid == "ref"]
    hand, sel = r139.medians(ref[(ref.by == "dsm") & (ref.family == "energy16")]), r139.medians(r139.auto(ref, "dsm"))
    mine = r139.medians(df)
    s, _ = r139.close(mine, hand, 0.0, 0.0)
    out["P1"] = (s >= 10, f"median excess at or below the hand-set kernel's in {s}/16 synthetic cells")
    _, r = r139.close(mine, hand, 0.0, 0.01)
    out["P2"] = (r >= 9, f"median test DSM within 1% of the hand-set kernel's in {r}/12 real cells")
    ratio = (mine / sel).reindex(sel.index)
    q = float(np.exp(np.log(ratio[ratio.index.get_level_values(0).isin(SYN)].astype(float)).mean()))
    out["P3"] = (q <= 1.25, f"excess over E139's selection with 256 validation sequences: geometric mean {q:.2f}")
    g = df[df.dataset == "gauss"]
    out["P4"] = ((g.family == "mixture1").mean() >= 0.75, f"mixture1 chosen on the Gaussian chain in {(g.family == 'mixture1').mean():.0%} of fits")
    frac = df.points / df.dataset.str.startswith("calcium").map(HAND_POINTS)
    out["P5"] = (float((frac <= 0.5).mean()) >= 0.75, f"at most half the paper's grid points in {(frac <= 0.5).mean():.0%} of fits")
    out["_tables"] = {"losses": pd.DataFrame(dict(auto=mine, hand=hand, e139_auto=sel)),
                      "chosen": df.groupby(["dataset", "n"]).agg(families=("family", lambda x: x.value_counts().to_dict()), points=("points", "median"),
                                                                 half_width=("half_width", "median"), seconds=("seconds", "median"))}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "outputs/hpc_E141"))
    ap.add_argument("--e139", default=str(ROOT / "outputs/hpc_E139"))
    a = ap.parse_args()
    v = judge(load(Path(a.dir)), r139.load(Path(a.e139)))
    pd.set_option("display.width", 200, "display.max_rows", 100, "display.max_colwidth", 80)
    for k, t in v.pop("_tables").items():
        print(f"\n{k}\n{t.to_string()}")
    print()
    for k, (ok, msg) in v.items():
        print(f"{k}: {'PASS' if k[0] == 'G' and ok else 'FAIL' if k[0] == 'G' else 'CONFIRMED' if ok else 'FALSIFIED'}  {msg}")
    return int(not all(ok for k, (ok, _) in v.items() if k[0] == "G"))


if __name__ == "__main__":
    raise SystemExit(main())
