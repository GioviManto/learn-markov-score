#!/usr/bin/env python
"""E91 G1: the stalled clean neural-kernel fits of E58, by the rule registered in experiments/registry/E91.json.

A width-16 clean fit (arm energy_h16) of the paper's two cells (laplace, T0.3_h1_L32) is STALLED if its final learning
rate is below 1e-6 (amended from 1e-10), or if its pooled test error is within 5% of the best linear denoiser's (lmmse, same seed and n)
while the ideal (true-kernel family) error is below half of the linear one. Writes outputs/E91_list/stalled.csv.
"""
from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CELLS = ("laplace", "T0.3_h1_L32")


def load() -> pd.DataFrame:
    fs = [f for f in glob.glob(str(ROOT / "outputs" / "hpc_E58_kern_*" / "kernels.csv"))]
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d = d[d.cell.isin(CELLS)]
    return d.drop_duplicates(["cell", "seed", "n_chains", "arm"])          # one row per fit (risk_pooled repeats per level)


def stalled(d: pd.DataFrame) -> pd.DataFrame:
    key = ["cell", "seed", "n_chains"]
    e = d[d.arm == "energy_h16"].set_index(key)
    lin = d[d.arm == "lmmse"].set_index(key)["risk_pooled"]
    ideal = d[d.arm == "ideal"].set_index(key)["risk_pooled"]
    e = e.join(lin.rename("lin")).join(ideal.rename("ideal"))
    lr_rule = e["final_lr"] < 1e-6          # amended 20 Nov from 1e-10 (E91.json amendment)
    floor_rule = (e["risk_pooled"] >= 0.95 * e["lin"]) & (e["ideal"] < 0.5 * e["lin"])
    e["rule"] = ["lr" if a else ("floor" if b else "") for a, b in zip(lr_rule, floor_rule)]
    return e[lr_rule | floor_rule].reset_index()[key + ["risk_pooled", "lin", "ideal", "final_lr", "rule"]]


def main() -> None:
    s = stalled(load())
    out = ROOT / "outputs" / "E91_list"
    out.mkdir(parents=True, exist_ok=True)
    s.to_csv(out / "stalled.csv", index=False)
    print(s.to_string())
    print("only_pairs=" + repr(tuple(f"{r.cell}:{r.seed}:{r.n_chains}" for r in s.itertuples())))


if __name__ == "__main__":
    main()
