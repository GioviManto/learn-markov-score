#!/usr/bin/env python
"""Read E143 (experiments/registry/E143.json): gates, P1-P6, D1-D3. Exit status 1 if a gate fails.

    PYTHONPATH=src python tools/core/read_e143.py [--dir outputs/hpc_E143]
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

ROOT, SYN = r139.ROOT, r139.SYN
CRITERIA = ("evidence", "denoising", "noisy evidence")
N_PROBLEMS, N_FAMILIES = 188, 9


def load(d: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((d / "problems").glob("*.json")):
        x = json.loads(f.read_text())
        rows += [dict(r, seconds=x["seconds"]) for r in x["rows"]]
    df = pd.DataFrame(rows)
    df["loss"] = np.where(df.dataset.isin(SYN), df.excess_own, df.test_dsm_own).astype(float)
    return df


def ratio(a: pd.Series, b: pd.Series) -> float:
    """Geometric mean over the synthetic cells of a / b."""
    r = (a / b).reindex(b.index).fillna(np.inf).astype(float)
    return float(np.exp(np.log(r[r.index.get_level_values(0).isin(SYN)]).mean()))


def judge(df: pd.DataFrame, ref: pd.DataFrame) -> dict:
    out = {}
    full = [len(df[df.criterion == c].drop_duplicates(["dataset", "seed", "n"])) for c in CRITERIA]
    fits = ref.drop_duplicates(["dataset", "seed", "n", "family", "by"])
    ok = bool(np.isfinite(df.loss).all() and np.isfinite(ref.loss.astype(float)).all())
    out["G1"] = (min(full) == N_PROBLEMS and len(fits) == 2 * N_FAMILIES * N_PROBLEMS and ok,
                 f"problems per criterion {full} of {N_PROBLEMS}; stack fits {len(fits)}/{2 * N_FAMILIES * N_PROBLEMS}; all finite {ok}")
    gap = (df.test_dsm_own / df.test_dsm_ref - 1).abs()
    out["G2"] = (float((gap < 2e-3).mean()) >= 0.95, f"own grid within 0.2% of the paper's grid in {(gap < 2e-3).mean():.1%} of fits, largest gap {gap.max():.1e}")
    med = {c: r139.medians(df[df.criterion == c]) for c in CRITERIA}
    hand, val = r139.medians(ref[(ref.by == "dsm") & (ref.family == "energy16")]), r139.medians(r139.auto(ref, "dsm"))
    s, r = r139.close(med["denoising"], hand, 0.0, 0.01)
    out["P1"] = (s >= 10, f"denoising: median excess at or below the hand-set kernel's in {s}/16 synthetic cells")
    out["P2"] = (r >= 10, f"denoising: median test DSM within 1% of the hand-set kernel's in {r}/12 real cells")
    s, r = r139.close(med["evidence"], hand, 0.0, 0.01)
    out["P3"] = (r >= 9, f"evidence: median test DSM within 1% of the hand-set kernel's in {r}/12 real cells (synthetic at or below: {s}/16)")
    q = ratio(med["evidence"], med["denoising"])
    out["P4"] = (0.85 <= q <= 1.15, f"excess chosen by evidence over chosen by denoising, geometric mean over the synthetic cells {q:.3f}")
    syn = df.dataset.isin(SYN)
    a, b = df.settled[syn].mean(), df.settled[~syn].mean()
    out["P5"] = (a >= 0.95 and b >= 0.8, f"the automatic grid settles in {a:.0%} of synthetic and {b:.0%} of real fits")
    q = ratio(med["denoising"], val)
    out["P6"] = (q <= 1.5, f"denoising over the choice with 256 validation sequences, geometric mean over the synthetic cells {q:.3f}")
    out["_tables"] = {
        "D1 losses": pd.DataFrame({**med, "hand-set": hand, "validation set": val}),
        "D2 chosen": df.groupby(["dataset", "n", "criterion"]).agg(families=("family", lambda x: x.value_counts().to_dict()), points=("points", "median"),
                                                                  half_width=("half_width", "median"), em_steps=("em_steps", "median")),
        "D3 seconds per problem (three criteria)": df.groupby(["dataset", "n"]).seconds.median().unstack()}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "outputs/hpc_E143"))
    a = ap.parse_args()
    v = judge(load(Path(a.dir)), r139.load(Path(a.dir)))
    pd.set_option("display.width", 200, "display.max_rows", 100, "display.max_colwidth", 80)
    for k, t in v.pop("_tables").items():
        print(f"\n{k}\n{t.to_string()}")
    print()
    for k, (ok, msg) in v.items():
        print(f"{k}: {'PASS' if k[0] == 'G' and ok else 'FAIL' if k[0] == 'G' else 'CONFIRMED' if ok else 'FALSIFIED'}  {msg}")
    return int(not all(ok for k, (ok, _) in v.items() if k[0] == "G"))


if __name__ == "__main__":
    raise SystemExit(main())
