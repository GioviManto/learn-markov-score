"""Read E86 (EM at n = 8192, 32768 on the Laplace chain) against experiments/registry/E86.json.

    python tools/core/read_e86.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from _jgb_review import ROOT, csvs, seed_mean, seed_values, verdict, wins

SEEDS = tuple(range(8))
SIZES = (8192, 32768)


def load():
    cap = csvs("outputs/hpc_E86_n*/capacity.csv")
    cap = cap[(cap.region == "all") & (cap.arm == "em_bp")].drop_duplicates(["seed", "n_chains"])
    mix = cap.assign(arm="mixture")[["seed", "n_chains", "arm", "risk"]]
    e02 = pd.read_csv(ROOT / "outputs/E02a/capacity.csv")
    e02 = e02[(e02.region == "all") & (e02.arm == "em_bp") & (e02.components == 8) & (e02.n_chains == 2048)]
    e02 = e02.drop_duplicates(["seed", "n_chains"]).assign(arm="mixture")[["seed", "n_chains", "arm", "risk"]]
    k = csvs("outputs/hpc_E86_n*/kernels.csv").drop_duplicates(["seed", "n_chains", "arm"]).copy()
    k["risk"] = np.where(k.failed.fillna(0) == 1, np.nan, k.risk_pooled)
    k = k.assign(arm="energy")[["seed", "n_chains", "arm", "risk"]]
    sys.path.insert(0, str(ROOT / "tools" / "core"))
    import read_e58
    d58 = read_e58.load()
    d58 = d58[(d58.cell == "laplace") & d58.arm.isin(["energy_h16", "window", "mlp"])][["seed", "n_chains", "arm", "risk"]]
    return pd.concat([mix, e02, k, d58], ignore_index=True)


def predictions(d):
    v = lambda arm, n: seed_values(d, SEEDS, arm=arm, n_chains=n)
    out = {}
    w1, w2 = wins(v("mixture", 8192), v("mixture", 2048)), wins(v("mixture", 32768), v("mixture", 8192))
    out["P1"] = verdict("P1", w1 >= 7 and w2 >= 7, f"8192 < 2048 {w1}/8, 32768 < 8192 {w2}/8")
    r = {n: seed_mean(v("energy", n)) / seed_mean(v("energy_h16", n)) for n in SIZES}
    out["P2"] = verdict("P2", all(np.isfinite(x) and x >= 2 for x in r.values()),
                        ", ".join(f"n={n} EM/clean {x:.2f}" for n, x in r.items()))
    det, ok = [], True
    for n in SIZES:
        for k in ("mixture", "energy"):
            for net in ("window", "mlp"):
                w = wins(v(k, n), v(net, n)); ok &= w == 8; det.append(f"n={n} {k}<{net} {w}/8")
    out["P3"] = verdict("P3", ok, "; ".join(det))
    return out


def main():
    d = load()
    print("E86 predictions"); predictions(d)
    print(d.groupby(["n_chains", "arm"]).risk.median().unstack().round(4).to_string())


if __name__ == "__main__":
    main()
