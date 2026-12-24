#!/usr/bin/env python
"""Read E144 (experiments/registry/E144.json): gates, P1-P3, D1. Exit status 1 if a gate fails.

    PYTHONPATH=src python tools/core/read_e144.py [--dir outputs/hpc_E144] [--before outputs/hpc_E143]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import read_e139 as r139  # noqa: E402
import read_e143 as r143  # noqa: E402

KEY, N_PROBLEMS, OUTLIER = ["dataset", "seed", "n"], 10, ("calcium7", 7, 128)


def gmean(x) -> float:
    x = np.asarray(x, float)
    return float(np.exp(np.log(x).mean())) if len(x) and np.isfinite(x).all() else float("inf")


def judge(new: pd.DataFrame, old: pd.DataFrame, ref: pd.DataFrame) -> dict:
    hand = ref[(ref.by == "dsm") & (ref.family == "energy16")].set_index(KEY).loss.astype(float)
    a, b = (d.set_index([*KEY, "criterion"]).sort_index() for d in (new, old))
    b = b.reindex(a.index)
    t = pd.DataFrame({"before": b.loss, "after": a.loss, "width before": b.half_width, "width after": a.half_width, "points": a.points,
                      "family before": b.family, "family after": a.family, "settled": a.settled}).reset_index("criterion")
    h = hand.reindex(t.index)
    t["before / hand"], t["after / hand"], t["after / before"] = t.before / h, t.after / h, t.after / t.before
    by = {c: t[t.criterion == c] for c in r143.CRITERIA}
    n, ok = [len(x) for x in by.values()], bool(np.isfinite(t[["after / hand", "after / before"]].to_numpy(float)).all())
    out = {"G1": (n == [N_PROBLEMS] * 3 and ok, f"problems per criterion {n} of {N_PROBLEMS}; all finite {ok}")}
    w = int((t["width after"] > t["width before"]).sum())
    out["G2"] = (w == len(t) and len(t) > 0, f"a wider grid than E143's in {w}/{len(t)} fits")
    q = {c: float(x["after / hand"].get(OUTLIER, np.inf)) for c, x in by.items()}
    out["P1"] = (max(q.values()) <= 1.10, "the outlier of E143, loss over the hand-set kernel's: " + ", ".join(f"{c} {v:.3f}" for c, v in q.items()))
    e, d = (gmean(by[c]["after / hand"]) for c in ("evidence", "denoising"))
    out["P2"] = (e <= 1.03 and d <= 1.04, f"loss over the hand-set kernel's, geometric mean: evidence {e:.3f}, denoising {d:.3f}")
    k = int((by["evidence"]["after / before"] <= 1.02).sum())
    out["P3"] = (k >= 8, f"evidence: at most 2% above E143's loss in {k}/{N_PROBLEMS} problems")
    out["_table"] = t
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(r139.ROOT / "outputs/hpc_E144"))
    ap.add_argument("--before", default=str(r139.ROOT / "outputs/hpc_E143"))
    a = ap.parse_args()
    v = judge(r143.load(Path(a.dir)), r143.load(Path(a.before)), r139.load(Path(a.before)))
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(v.pop("_table").sort_values(["criterion", "dataset", "n", "seed"]).round(4).to_string(), "\n")
    for k, (ok, msg) in v.items():
        print(f"{k}: {'PASS' if k[0] == 'G' and ok else 'FAIL' if k[0] == 'G' else 'CONFIRMED' if ok else 'FALSIFIED'}  {msg}")
    return int(not all(ok for k, (ok, _) in v.items() if k[0] == "G"))


if __name__ == "__main__":
    raise SystemExit(main())
