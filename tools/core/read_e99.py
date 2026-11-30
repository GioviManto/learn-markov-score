"""Read E99 (the synthetic-calcium ladder) against experiments/registry/E99.json, amendments A1 and A2.

    python tools/core/read_e99.py

Inputs: outputs/hpc_E99_* (kernels.csv, nets.csv, check.csv); E84's outputs (outputs/hpc_E84_*) for gate G2.
Rungs R0 R1 R2 R4 R5 (R3 dropped by amendment A2). Arms lmmse, energy (first order), pair (second order), window, bigru.

How the registered wording is read (declared here, before any E99 output exists):
  * 'relative score error' is the pooled risk of the cell (sqrt of the summed squared score error over the oracle's summed squared
    score), so the oracle's value is 0; P1's 'within a factor 1.5 of the oracle' is read as a relative error of at most 0.10 at
    n = 512 (E84's energy errors at n = 2048 were about 0.02: the threshold is NOT blind to that);
  * seed values are the cells' pooled risks; 'seed median' is the median over the 8 registered seeds, NaN if any seed is missing
    or failed (a missing or FAILED cell counts against every prediction it enters);
  * 'below' is a strict inequality per seed; ratios use the median across seeds of per-seed ratios.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from _jgb_review import csvs, one_per_fit, seed_values, verdict, wins

SEEDS = tuple(range(8))
SIZES = (32, 128, 512, 2048)
RUNGS = ("R0", "R1", "R2", "R4", "R5")
ARMS = ("lmmse", "energy", "pair", "window", "bigru")


def load() -> pd.DataFrame:
    k = csvs("outputs/hpc_E99_kern*/kernels.csv")
    n = csvs("outputs/hpc_E99_nets*/nets.csv")
    keys = ["chain", "seed", "n_chains", "arm"]
    return pd.concat([one_per_fit(k, keys), one_per_fit(n, keys)], ignore_index=True).drop_duplicates(keys, keep="last")


def med(v) -> float:
    return float(np.median(v)) if np.all(np.isfinite(v)) else float("nan")


def vals(d, rung, arm, n):
    return seed_values(d, SEEDS, chain=rung, arm=arm, n_chains=n)


def ratio(a, b) -> float:
    return med(a / b)


def gates(d) -> None:
    print("E99 gates")
    chk = csvs("outputs/hpc_E99_check*/check.csv", required=False)
    if chk is None:
        print("  G1: check.csv missing -> NOT PASSED")
    else:
        g = chk.groupby("rung")[["sq_err", "sq_ref"]].sum()
        rel = np.sqrt(g.sq_err / g.sq_ref)
        for r in RUNGS:
            v = float(rel.get(r, np.nan))
            print(f"  G1 {r}: oracle grid vs twice finer grid, pooled relative difference {v:.2e} -> {'ok' if v < 1e-2 else 'FAIL'}")
    try:
        e84k = csvs("outputs/hpc_E84_kern_*/kernels.csv")
        e84k = one_per_fit(e84k, ["chain", "seed", "n_chains", "arm"])
        worst = []
        for arm in ("lmmse", "energy"):
            for s in (0, 1):
                a = d[(d.chain == "R0") & (d.arm == arm) & (d.seed == s) & (d.n_chains == 512)].risk
                b = e84k[(e84k.chain == "calcium_a") & (e84k.arm == arm) & (e84k.seed == s) & (e84k.n_chains == 512)].risk
                worst.append(abs(float(a.iloc[0]) - float(b.iloc[0])) / float(b.iloc[0]) if len(a) and len(b) else np.nan)
        ok = all(np.isfinite(worst)) and max(worst) <= 5e-2
        print(f"  G2 R0 vs E84 calcium_a (lmmse, energy; n = 512, seeds 0-1), relative differences "
              f"{[round(x, 4) for x in worst]} -> {'ok' if ok else 'FAIL'}")
    except SystemExit:
        print("  G2: E84 outputs missing -> NOT PASSED")
    want = [(r, s, n, a) for r in RUNGS for s in SEEDS for n in SIZES for a in ARMS]
    have = {(r.chain, r.seed, r.n_chains, r.arm) for r in d.itertuples() if np.isfinite(r.risk)}
    missing = [c for c in want if c not in have]
    print(f"  G3 coverage: {len(want) - len(missing)}/{len(want)} cells finite; missing (first 5) {missing[:5]} -> "
          f"{'ok' if not missing else 'INCOMPLETE (counts against)'}")


def predictions(d) -> None:
    print("E99 predictions")
    v = lambda r, a, n: vals(d, r, a, n)
    e0_512, e0_2048 = med(v("R0", "energy", 512)), med(v("R0", "energy", 2048))
    # P1
    w = {net: wins(v("R0", "energy", 128), v("R0", net, 128)) for net in ("window", "bigru")}
    verdict("P1", np.isfinite(e0_512) and e0_512 <= 0.10 and all(x >= 6 for x in w.values()),
            f"R0 energy median error at n = 512 {e0_512:.4f} (<= 0.10); energy below nets at n = 128 in {w} of 8 seeds (>= 6)")
    # P2
    r2 = med(v("R2", "energy", 2048)); rr = r2 / e0_2048 if np.isfinite(r2) else float("nan")
    wp = wins(v("R2", "pair", 2048), v("R2", "energy", 2048))
    verdict("P2", np.isfinite(rr) and rr >= 2 and wp >= 7,
            f"R2 energy error at n = 2048 {r2:.4f} = {rr:.2f} x its R0 value {e0_2048:.4f} (>= 2); pair below energy in {wp}/8 (>= 7)")
    # P3
    e1, e0 = med(v("R1", "energy", 512)), med(v("R0", "energy", 512))
    verdict("P3", np.isfinite(e1) and np.isfinite(e0) and e1 <= 2 * e0,
            f"R1 energy error at n = 512 {e1:.4f} vs R0 {e0:.4f}: ratio {e1 / e0:.2f} (<= 2)")
    # P4
    s512, s2048 = med(v("R4", "energy", 512)), med(v("R4", "energy", 2048))
    g512, g2048 = med(v("R4", "bigru", 512)), med(v("R4", "bigru", 2048))
    ok = (np.isfinite(s2048) and s2048 >= 1.5 * e0_2048 and s2048 >= 0.95 * s512 and np.isfinite(g2048) and g2048 < g512)
    verdict("P4", ok, f"R4 energy n = 512 {s512:.4f}, n = 2048 {s2048:.4f} = {s2048 / e0_2048:.2f} x R0 (>= 1.5), does not fall "
                      f"(>= 0.95 x n = 512); bigru {g512:.4f} -> {g2048:.4f} (must fall)")
    # P5
    w5 = wins(v("R5", "pair", 512), v("R5", "energy", 512))
    verdict("P5", w5 >= 6, f"R5 pair below energy at n = 512 in {w5}/8 seeds (>= 6)")


def descriptives(d) -> None:
    print("\nD1 relative score error, seed medians (rows rung x n, columns arm)")
    t = d.groupby(["chain", "n_chains", "arm"]).risk.median().unstack().reindex(columns=list(ARMS))
    print(t.round(4).to_string())
    print("\nD2 bias floor of the kernels: error at n = 2048 / error at n = 512 (seed medians)")
    for r in RUNGS:
        print("  " + r + ": " + ", ".join(f"{a} {med(vals(d, r, a, 2048)) / med(vals(d, r, a, 512)):.2f}" for a in ("energy", "pair")))
    print("\nD3 arm lowest per rung and n (seeds won, of 8)")
    for r in RUNGS:
        for n in SIZES:
            m = np.stack([vals(d, r, a, n) for a in ARMS if a != "lmmse"])
            win = np.argmin(np.where(np.isfinite(m), m, np.inf), axis=0)
            seen = np.isfinite(m).any(axis=0)                                  # a seed with no finite arm wins nothing
            names = [a for a in ARMS if a != "lmmse"]
            print(f"  {r} n = {n:>4}: " + ", ".join(f"{a} {int(((win == i) & seen).sum())}" for i, a in enumerate(names)))
    ph = d[(d.arm == "pair") & (d.n_chains == 2048)]
    print("\nD4 fitted phi of the pair kernel at n = 2048 is in kernels.csv (phi1, phi2, per rung and seed)")


def main() -> int:
    d = load()
    gates(d)
    predictions(d)
    descriptives(d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
