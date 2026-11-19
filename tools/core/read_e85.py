"""Read E85 (transformer and BiGRU on the Allen-Cahn field, clean DSM) against experiments/registry/E85.json.

    python tools/core/read_e85.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from _jgb_review import ROOT, csvs, one_per_fit, seed_mean, seed_values, verdict, wins

SEEDS = tuple(range(8))
SIZES = (32, 128, 512, 2048, 8192, 32768)
CELL = "T0.3_h1_L32"


def load():
    e85 = one_per_fit(csvs("outputs/hpc_E85/nets.csv"), ["cell", "seed", "n_chains", "arm"])
    sys.path.insert(0, str(ROOT / "tools" / "core"))
    import read_e58
    d58 = read_e58.load()
    d58 = d58[(d58.cell == CELL) & d58.arm.isin(["energy_h16", "window", "mlp"])][["seed", "n_chains", "arm", "risk"]]
    k55 = csvs("outputs/hpc_E55_kern_T0.3_h1_L32/kernels.csv")
    k55 = k55[(k55.selection == "risk") & (k55.seed < 8)].drop_duplicates(["seed", "n_chains"])
    k55 = k55.assign(arm="e55_energy")[["seed", "n_chains", "arm", "risk"]]
    return pd.concat([e85[["seed", "n_chains", "arm", "risk"]], d58, k55], ignore_index=True)


def predictions(d):
    v = lambda arm, n: seed_values(d, SEEDS, arm=arm, n_chains=n)
    out = {}
    det = [f"n={n} {wins(v('energy_h16', n), v('transformer', n))}/8" for n in SIZES]
    out["P1"] = verdict("P1", all(wins(v("energy_h16", n), v("transformer", n)) >= 7 for n in SIZES), "; ".join(det))
    w = wins(v("e55_energy", 2048), v("transformer", 2048))
    out["P2"] = verdict("P2", w >= 6, f"E55 EM kernel < transformer at n=2048 {w}/8")
    w = wins(v("transformer", 32768), v("window", 32768))
    out["P3"] = verdict("P3", w >= 6, f"transformer < window at n=32768 {w}/8")
    return out


def main():
    d = load()
    print("E85 predictions"); predictions(d)
    print("D1 seed medians:"); print(d.groupby(["n_chains", "arm"]).risk.median().unstack().round(4).to_string())


if __name__ == "__main__":
    main()
