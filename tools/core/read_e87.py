"""Read E87 (networks' train/test DSM losses along training) against experiments/registry/E87.json.

    python tools/core/read_e87.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from _jgb_review import csvs, verdict

SEEDS = tuple(range(8))
SIZES = (32, 128, 512, 2048)
ARCHS = ("transformer", "bigru", "tcn", "unet", "mlp", "window")
LAST = 32000


def load():
    return csvs("outputs/hpc_E87_s*/curves.csv"), csvs("outputs/hpc_E87_s*/floors.csv")


def _oracle(floors):
    o = floors[floors.arch == "oracle"].set_index(["seed", "n_chains"])
    return o.test_dsm, o.train_dsm


def gate(curves, floors):
    o_test, _ = _oracle(floors)
    c = curves.join(o_test.rename("oracle_test"), on=["seed", "n_chains"])
    bad = c[c.test_dsm < c.oracle_test]
    print(f"  G1: {len(bad)} network checkpoints below the oracle's test DSM loss {'ok' if bad.empty else 'FAIL'}")
    return bad.empty


def predictions(curves, floors):
    o_test, _ = _oracle(floors)
    c = curves.join(o_test.rename("oracle_test"), on=["seed", "n_chains"])
    c["excess"] = c.test_dsm - c.oracle_test
    out = {}
    # P1: at n = 32, last-step excess >= 2 x its minimum (seed medians), for >= 5 of 6 networks
    n32 = c[c.n_chains == 32]
    hits = []
    for a in ARCHS:
        g = n32[n32.arch == a]
        if g.seed.nunique() < len(SEEDS):
            continue
        med = g.groupby("step").excess.median()
        if LAST in med and med[LAST] >= 2 * med.min():
            hits.append(a)
    out["P1"] = verdict("P1", len(hits) >= 5, f"{len(hits)}/6 networks: {', '.join(hits)}")
    # P2: train < test at n = 32; gap at 2048 < gap at 32 / 4
    ok, det = True, []
    for a in ARCHS:
        gap = {}
        for n in (32, 2048):
            g = c[(c.arch == a) & (c.n_chains == n) & (c.step == LAST)]
            gap[n] = float((g.test_dsm - g.train_dsm).median()) if g.seed.nunique() == len(SEEDS) else np.nan
        good = np.isfinite(gap[32]) and gap[32] > 0 and np.isfinite(gap[2048]) and gap[2048] < gap[32] / 4
        ok &= bool(good); det.append(f"{a} gap32 {gap[32]:.4f} gap2048 {gap[2048]:.4f}")
    out["P2"] = verdict("P2", ok, "; ".join(det))
    # P3: Spearman(excess, test_risk^2) over checkpoints, median over (arch, n, seed) >= 0.9
    rhos = []
    for _, g in c.groupby(["arch", "n_chains", "seed"]):
        if len(g) >= 3:
            rhos.append(pd.Series(g.excess.to_numpy()).corr(pd.Series(g.test_risk.to_numpy() ** 2), method="spearman"))
    med = float(np.nanmedian(rhos)) if rhos else np.nan
    out["P3"] = verdict("P3", np.isfinite(med) and med >= 0.9, f"median Spearman {med:.3f} over {len(rhos)} curves")
    # P4: energy_clean's test excess below every network's best in >= 7/8 seeds, at every n
    e = floors[floors.arch == "energy_clean"].set_index(["seed", "n_chains"]).test_dsm
    ok, det = True, []
    for n in SIZES:
        best = c[c.n_chains == n].groupby(["seed", "arch"]).excess.min().unstack()
        w = 0
        for s in SEEDS:
            ec = e.get((s, n), np.nan) - o_test.get((s, n), np.nan)
            row = best.loc[s] if s in best.index else None
            if row is not None and np.isfinite(ec) and row.notna().sum() == len(ARCHS) and (ec < row).all():
                w += 1
        ok &= w >= 7; det.append(f"n={n} {w}/8")
    out["P4"] = verdict("P4", ok, "; ".join(det))
    return out


def main():
    curves, floors = load()
    print("E87 gate"); gate(curves, floors)
    print("E87 predictions"); predictions(curves, floors)


if __name__ == "__main__":
    main()
