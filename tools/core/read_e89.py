#!/usr/bin/env python
"""E89 reader: gates G1-G3 and predictions P1-P5 as worded in experiments/registry/E89.json."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "outputs" / "E89"
FIELD = "T0.3_h1_L32"


def load():
    d = pd.read_csv(D / "dsm.csv")
    d["family"] = d["family"].astype(str)
    return d, pd.read_csv(D / "rescored_checks.csv")


def med(d, src, cell, arm, n, col="excess", family=None):
    x = d[d.source.isin(src if isinstance(src, (list, tuple)) else [src]) & (d.cell == cell) & (d.arm == arm) &
          (d.n_chains == n)]
    if family is not None:
        x = x[x.family == str(family)]
    x = x.drop_duplicates(["source", "seed", "family"], keep="last")
    return float(x[col].median()) if len(x) else float("nan")


def main() -> None:
    d, c = load()
    # G1: formula Bayes loss vs E87's empirical oracle on the same bundle (Laplace seed 0)
    b = d[(d.source == "E58") & (d.cell == "laplace") & (d.arm == "lmmse") & (d.seed == 0)].bayes.iloc[0]
    e87 = d[(d.source == "E87") & (d.seed == 0)].bayes.iloc[0]
    g1 = abs(b - e87) / e87
    print(f"G1 Bayes formula {b:.4f} vs E87 empirical oracle {e87:.4f}: {g1:.2%} -> {'pass' if g1 <= 0.015 else 'FAIL'}")
    g2 = int(c.g2.sum())
    print(f"G2 regenerated bundle hashes equal to stored: {g2}/{len(c)} -> {'pass' if g2 == len(c) else 'FAIL'}")
    g3 = float(c.rel_diff.max())
    print(f"G3 worst relative difference of the rescored pooled error: {g3:.2e} -> {'pass' if g3 <= 1e-6 else 'FAIL'}")
    for src, x in c.groupby("source"):
        print(f"     {src}: worst {x.rel_diff.max():.2e}, median {x.rel_diff.median():.2e}, bundles {int(x.g2.sum())}/{len(x)}")

    res = {}
    # P1 Laplace n = 2048: both EM kernels below every network (medians)
    em = {"mixture": med(d, ["E02a"], "laplace", "mixture_em", 2048), "neural": med(d, "E56", "laplace", "energy", 2048)}
    nets = {"mlp": med(d, "E58", "laplace", "mlp", 2048), "window": med(d, "E58", "laplace", "window", 2048)}
    nets.update({a: med(d, "E87", "laplace", a, 2048) for a in ("transformer", "bigru", "tcn", "unet")})
    res["P1"] = all(v < min(nets.values()) for v in em.values())
    print("P1", {k: f"{v:.2e}" for k, v in em.items()}, "best net", f"{min(nets.values()):.2e}")
    # P2 field, every n >= 512: neural kernel (EM) below window, MLP, transformer, BiGRU
    ok = True
    for n in (512, 2048, 8192, 32768):
        nk = med(d, "E55", FIELD, "energy_em", n)
        others = [med(d, "E58", FIELD, "window", n), med(d, "E58", FIELD, "mlp", n),
                  med(d, "E85", FIELD, "transformer", n), med(d, "E85", FIELD, "bigru", n)]
        ok &= all(nk < o for o in others)
        print(f"P2 n={n}: nk {nk:.2e}, nets min {min(others):.2e}")
    res["P2"] = ok
    # P3 price of noisy data at 2048, both panels
    lap = med(d, "E56", "laplace", "energy", 2048) / med(d, "E58", "laplace", "energy_h16", 2048)
    fld = med(d, "E55", FIELD, "energy_em", 2048) / med(d, "E58", FIELD, "energy_h16", 2048)
    res["P3"] = lap > 1 and fld > 1
    print(f"P3 EM/clean at 2048: Laplace {lap:.1f}, field {fld:.1f}")
    # P4 second-order chains, n = 2048
    phis = (0.0, 0.1, 0.2, 0.3, 0.4, 0.6)
    first = [med(d, "E62", "ar2", "first", 2048, family=p) for p in phis]
    mono = all(b2 > a2 for a2, b2 in zip(first, first[1:]))
    pair_ok = all(med(d, "E62", "ar2", "pair", 2048, family=p) <
                  min(med(d, "E62", "ar2", "window", 2048, family=p), med(d, "E62", "ar2", "mlp", 2048, family=p))
                  for p in (-0.3,) + phis)
    res["P4"] = mono and pair_ok
    print("P4 first-order excess by phi2:", " ".join(f"{p}:{v:.2e}" for p, v in zip(phis, first)), "monotone", mono,
          "pair below best net", pair_ok)
    # P5 Spearman over all converted (source, cell, family, arm, n) medians
    g = d.groupby(["source", "cell", "family", "arm", "n_chains"]).agg(excess=("excess", "median"), risk=("risk", "median"))
    g = g.replace([np.inf, -np.inf], np.nan).dropna()
    g = g[g.risk > 0]
    rho = spearmanr(g.excess, g.risk).correlation
    res["P5"] = rho > 0.9
    print(f"P5 Spearman(excess, relative error) over {len(g)} medians: {rho:.3f}")
    print({k: ("CONFIRMED" if v else "FALSIFIED") for k, v in res.items()})


if __name__ == "__main__":
    main()
