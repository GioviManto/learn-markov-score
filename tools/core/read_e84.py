"""Read E84 (synthetic calcium imaging) against experiments/registry/E84.json.

    python tools/core/read_e84.py

Chains calcium_a (gamma 0.9, p 0.05) and calcium_b (gamma 0.95, p 0.02). Kernel arms (E61's): mixture, free4, energy (EM),
energy_clean (clean ML), lmmse (the Gaussian closure); networks mlp, window.
"""
from __future__ import annotations

import numpy as np

from _jgb_review import csvs, one_per_fit, seed_mean, seed_values, verdict, wins

SEEDS = tuple(range(8))
SIZES = (128, 512, 2048)
CHAINS = {"calcium_a": 0.90, "calcium_b": 0.95}
T_SMALL, T_LARGE = 0.05, 0.9821


def load():
    k = csvs("outputs/hpc_E84_kern_*/kernels.csv")
    n = csvs("outputs/hpc_E84_nets/nets.csv")
    levels = k.copy()
    fits = [one_per_fit(k, ["chain", "seed", "n_chains", "arm"]), one_per_fit(n, ["chain", "seed", "n_chains", "arm"])]
    import pandas as pd
    return pd.concat(fits, ignore_index=True), levels


def gate(check):
    ok = True
    for chain, g in check.groupby("chain"):
        v = float(g.pooled.iloc[0]); ok &= v <= 1e-3
        print(f"  G1 {chain}: 701 vs 1401 points pooled {v:.2e} {'ok' if v <= 1e-3 else 'FAIL'}")
    return ok


def _level_mean(levels, chain, arm, t):
    g = levels[(levels.chain == chain) & (levels.arm == arm) & (levels.n_chains == 2048) & np.isclose(levels.t, t)]
    g = g[g.failed.fillna(0) == 0].set_index("seed").risk_level
    v = np.array([g.get(s, np.nan) for s in SEEDS], float)
    return seed_mean(v)


def predictions(d, levels):
    v = lambda c, arm, n=2048: seed_values(d, SEEDS, chain=c, arm=arm, n_chains=n)
    out = {}
    r1 = {c: seed_mean(v(c, "lmmse")) / seed_mean(v(c, "mixture")) for c in CHAINS}
    out["P1"] = verdict("P1", all(np.isfinite(x) and x >= 3 for x in r1.values()),
                        ", ".join(f"{c} lmmse/mixture {x:.2f}" for c, x in r1.items()))
    det, ok = [], True
    for c in CHAINS:
        a = _level_mean(levels, c, "lmmse", T_SMALL) / _level_mean(levels, c, "mixture", T_SMALL)
        b = _level_mean(levels, c, "lmmse", T_LARGE) / _level_mean(levels, c, "mixture", T_LARGE)
        ok &= bool(np.isfinite(a) and np.isfinite(b) and a > b); det.append(f"{c} t=0.05 {a:.2f} vs t=0.98 {b:.2f}")
    out["P2"] = verdict("P2", ok, "; ".join(det))
    det, ok = [], True
    for c in CHAINS:
        for n in SIZES:
            for k in ("mixture", "energy"):
                for net in ("mlp", "window"):
                    w = wins(v(c, k, n), v(c, net, n)); ok &= w >= 7
                    if w < 7: det.append(f"{c} n={n} {k}<{net} {w}/8")
    out["P3"] = verdict("P3", ok, "; ".join(det) or "every (chain, n, kernel, network) >= 7/8")
    det, ok = [], True
    for c, g in CHAINS.items():
        rows = d[(d.chain == c) & (d.arm == "mixture") & (d.n_chains == 2048)].set_index("seed")
        rho = []
        for s in SEEDS:
            th = rows.theta.get(s, None) if "theta" in rows else None
            rho.append(float(str(th).split(";")[0]) if isinstance(th, str) else np.nan)
        good = int(np.sum(np.abs(np.array(rho) - g) <= 0.02)); ok &= good >= 7; det.append(f"{c} |rho-gamma|<=0.02 {good}/8")
    out["P4"] = verdict("P4", ok, "; ".join(det) + " (rho = first entry of the mixture's theta)")
    det, ok = [], True
    for c in CHAINS:
        for n in SIZES:
            w = wins(v(c, "energy_clean", n), v(c, "energy", n)); ok &= w >= 7; det.append(f"{c} n={n} {w}/8")
    out["P5"] = verdict("P5", ok, "; ".join(det))
    return out


def main():
    d, levels = load()
    print("E84 gate"); gate(csvs("outputs/hpc_E84_check/check.csv"))
    print("E84 predictions"); predictions(d, levels)
    print("D1 seed means:")
    print(d.groupby(["chain", "n_chains", "arm"]).risk.mean().unstack().round(4).to_string())


if __name__ == "__main__":
    main()
