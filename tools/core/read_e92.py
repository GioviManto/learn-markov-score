#!/usr/bin/env python
"""E92 reader: gates G1-G2 and predictions P1-P5 as worded in experiments/registry/E92.json (a missing cell counts against)."""
from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ("laplace", "T0.3_h1_L32")
SIZES = (32, 128, 512, 2048)
SEEDS = (0, 1, 2, 3)
NETS = ("mlp", "window", "bigru", "transformer", "unet")


def load() -> pd.DataFrame:
    fs = sorted(glob.glob(str(ROOT / "outputs" / "hpc_E92_*" / "memorization.csv")))
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    return d.drop_duplicates(["data", "seed", "n_chains", "arm"], keep="last")


def sm(d, data, n, arm, col):
    """Seed mean over SEEDS; NaN (counts against) if any seed is missing."""
    x = d[(d.data == data) & (d.n_chains == n) & (d.arm == arm)]
    return float(x[col].mean()) if set(x.seed) >= set(SEEDS) else float("nan")


def main() -> None:
    d = load()
    k = d[d.arm.isin(["mixture_em", "energy_em", "energy_clean"])]
    g1 = float(k.g1_rel.max())
    print(f"G1 rebuilt kernels vs frozen error: worst {g1:.2e} -> {'pass' if g1 <= 1e-6 else 'FAIL'}")
    g2 = max(abs(sm(d, a, n, "exact", "frac_mem") - sm(d, a, n, "exact", "frac_mem_held")) for a in DATA for n in SIZES)
    print(f"G2 exact frac_mem vs frac_mem_held: worst {g2:.3f} -> {'pass' if g2 <= 0.01 else 'FAIL'}")
    res = {}
    res["P1"] = all(sm(d, a, n, "empirical", "frac_mem") >= 0.9 for a in DATA for n in (32, 128))
    kern = {"laplace": ("mixture_em", "energy_em", "energy_clean"), "T0.3_h1_L32": ("energy_em", "energy_clean")}
    ok = True
    for a in DATA:
        for n in SIZES:
            ex = sm(d, a, n, "exact", "frac_mem")
            for arm in kern[a]:
                fm, mr = sm(d, a, n, arm, "frac_mem"), sm(d, a, n, arm, "med_ratio")
                ok &= (fm <= ex + 0.01) and (mr >= 0.95)
    res["P2"] = ok
    res["P3"] = sum(sm(d, "laplace", 32, f"{net}_final", "frac_mem") >= 0.1 for net in NETS) >= 3
    res["P4"] = all(sm(d, a, n, f"{net}_sel", "frac_mem") <= 0.02 for a in DATA for n in (512, 2048) for net in NETS)
    gk = all(abs(sm(d, a, n, arm, "dsm_test") - sm(d, a, n, arm, "dsm_train")) <= 2e-3
             for a in DATA for n in SIZES for arm in kern[a])
    gn = all(sm(d, a, 32, f"{net}_final", "dsm_test") - sm(d, a, 32, f"{net}_final", "dsm_train") >= 0.05
             for a in DATA for net in NETS)
    res["P5"] = gk and gn
    print({p: ("CONFIRMED" if v else "FALSIFIED") for p, v in res.items()})
    arms = ["exact", "empirical", "oracle_sampler", "mixture_em", "energy_em", "energy_clean"] + \
           [f"{n}_{r}" for n in NETS for r in ("sel", "final")]
    for col in ("frac_mem", "med_ratio", "sw2"):
        for a in DATA:
            t = pd.DataFrame({arm: [sm(d, a, n, arm, col) for n in SIZES] for arm in arms}, index=SIZES).T
            print(f"\n{col} — {a} (seed means)\n{t.round(4).to_string()}")
    for a in DATA:
        t = pd.DataFrame({arm: [sm(d, a, n, arm, "dsm_test") - sm(d, a, n, arm, "dsm_train") for n in SIZES]
                          for arm in arms[1:]}, index=SIZES).T
        print(f"\nDSM test - train — {a}\n{t.round(4).to_string()}")


if __name__ == "__main__":
    main()
