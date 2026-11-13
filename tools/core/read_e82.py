"""Read E82 against its registered predictions (experiments/registry/E82.json).

    python tools/core/read_e82.py        # gates G1-G3, then P1-P5; exit 1 if a gate fails

Written before any E82 output existed. A failed or missing row counts against every prediction it enters.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEEDS = tuple(range(8))
SIZES = (128, 512, 2048)
NETS = ("mlp", "window", "tcn", "bigru", "transformer", "unet")
GLOBAL_NETS = ("bigru", "unet", "tcn", "transformer")
ARMS = ("tree_mixture", "tree_energy", "chain_mixture", "lmmse") + NETS
CHAIN_RATIO = 2.2                    # E03's best network over E02a's mixture on the chain at N = 2048 (registered)


def load(pattern="outputs/hpc_E82_s*/arms.csv") -> pd.DataFrame:
    files = sorted(glob.glob(str(ROOT / pattern)))
    if not files:
        raise SystemExit(f"no E82 output matches {pattern}")
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    df = df.drop_duplicates(["seed", "n_chains", "arm"]).copy()
    df["risk"] = np.where(df.failed == 0, df.risk_pooled, np.nan)
    return df


def load_gates(pattern="outputs/hpc_E82_check/gates.csv") -> pd.DataFrame:
    files = sorted(glob.glob(str(ROOT / pattern)))
    return pd.concat([pd.read_csv(p) for p in files], ignore_index=True) if files else pd.DataFrame(columns=["gate", "t", "rel_error"])


def gates(df: pd.DataFrame, g: pd.DataFrame, seeds=SEEDS, sizes=SIZES) -> dict:
    g1 = float(g[g.gate == "G1"].rel_error.max()) if (g.gate == "G1").any() else float("inf")
    g2 = float(g[g.gate == "G2"].rel_error.max()) if (g.gate == "G2").any() else float("inf")
    mix = df[df.arm == "tree_mixture"]
    n_fits = len(mix)
    g3 = float(mix.monotone_violation.max()) if n_fits else float("inf")
    return {"G1": bool(g1 <= 1e-9), "G1_worst": g1, "G2": bool(g2 < 1e-3), "G2_worst": g2,
            "G3": bool(n_fits == len(seeds) * len(sizes) and np.isfinite(g3) and g3 <= 1e-9), "G3_worst": g3,
            "G3_fits": n_fits}


def table(df: pd.DataFrame, seeds=SEEDS, sizes=SIZES, arms=ARMS) -> pd.DataFrame:
    t = df.set_index(["n_chains", "arm", "seed"]).risk
    idx = pd.MultiIndex.from_product([sizes, arms, seeds], names=["n_chains", "arm", "seed"])
    return t.reindex(idx).unstack("seed")


def best_net(mean: pd.Series, n: int, nets=NETS):
    """(name, seed-mean error) of the network with the lowest seed-mean error at N; a network with a hole is skipped."""
    m = pd.Series({a: float(mean.get((n, a), np.nan)) for a in nets}).dropna()
    if m.empty:
        return None, float("nan")
    return str(m.idxmin()), float(m.min())


def verdicts(df: pd.DataFrame, seeds=SEEDS, sizes=SIZES) -> dict:
    tab = table(df, seeds, sizes)
    mean = tab.mean(axis=1, skipna=False)
    bests = {n: best_net(mean, n) for n in sizes}

    def row(n, arm):
        return tab.loc[(n, arm)].to_numpy(dtype=float)

    def below_best(arm, n):
        name = bests[n][0]
        return bool(name is not None and (row(n, arm) < row(n, name)).all())

    p1 = bool(all(below_best("tree_mixture", n) for n in sizes))
    p2 = below_best("tree_energy", 2048)
    chain_2048 = float(mean.get((2048, "chain_mixture"), np.nan))
    p3 = bool(chain_2048 > bests[2048][1]
              and all((row(n, "chain_mixture") > row(n, "tree_mixture")).all() for n in sizes))
    p4 = bool(bests[2048][0] in GLOBAL_NETS)
    tree_2048 = float(mean.get((2048, "tree_mixture"), np.nan))
    ratio = bests[2048][1] / tree_2048 if np.isfinite(tree_2048) and tree_2048 > 0 else float("nan")
    p5 = bool(ratio > CHAIN_RATIO)
    return {"P1": p1, "P2": p2, "P3": p3, "P4": p4, "P5": p5, "best_network": bests, "ratio_2048": ratio, "means": mean}


def main() -> int:
    df = load()
    g = gates(df, load_gates())
    print(f"G1 Gaussian closed form: worst {g['G1_worst']:.2e} -> {'pass' if g['G1'] else 'FAIL'}")
    print(f"G2 401 against 801 points: worst {g['G2_worst']:.2e} -> {'pass' if g['G2'] else 'FAIL'}")
    print(f"G3 EM monotone: worst drop per link {g['G3_worst']:.2e} over {g['G3_fits']} fits -> {'pass' if g['G3'] else 'FAIL'}")
    v = verdicts(df)
    print({k: ("CONFIRMED" if x else "FALSIFIED") for k, x in v.items() if k.startswith("P")})
    print("best network by N:", v["best_network"], " ratio best network / tree_mixture at 2048:", round(v["ratio_2048"], 2))
    print(v["means"].unstack("n_chains").round(4).to_string())
    print("seconds per EM iteration (median):")
    print(df[df.arm.isin(("tree_mixture", "tree_energy", "chain_mixture"))].groupby(["arm", "n_chains"]).sec_per_iter
          .median().unstack("n_chains").round(2).to_string())
    return 0 if (g["G1"] and g["G2"] and g["G3"]) else 1


if __name__ == "__main__":
    sys.exit(main())
