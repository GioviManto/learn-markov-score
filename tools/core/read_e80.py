"""Read E80 against its registered predictions (experiments/registry/E80.json).

    python tools/core/read_e80.py        # gates G1-G2, then P1-P6; exit 1 if a gate fails

Written before any E80 output existed. For every (seed, N, arm) the learning rate with the lowest VALIDATION error is
kept (the registered selection); a cell with a missing or failed learning rate counts against its arm: the arm's value
for that (seed, N) is NaN and every prediction it enters is not confirmed.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (0, 1, 2, 3)
SIZES = (2048, 8192, 32768, 131072)
LRS = (1e-3, 3e-4)
ARMS = ("mlp_h128", "mlp_h512", "window_r4_w64", "window_r4_w256", "window_r8_w256", "tcn_c64", "bigru_h32", "bigru_h128")
FLOOR_R4, FLOOR_R8 = 0.0299, 0.0066            # E15, exact, pooled over the twelve levels (outputs/E15/locality.csv)


# ---------------------------------------------------------------------------------------- loading

def load_nets(pattern="outputs/hpc_E80_n*/nets.csv") -> pd.DataFrame:
    """One row per (seed, N, arm, learning rate): the pooled test error of the selected checkpoint."""
    files = sorted(glob.glob(str(ROOT / pattern)))
    if not files:
        raise SystemExit(f"no E80 output matches {pattern}")
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    df = df[df.failed == 0]
    return df.drop_duplicates(["seed", "n_chains", "arm", "lr"]).assign(risk=lambda d: d.risk_pooled)


def per_level(pattern="outputs/hpc_E80_n*/nets.csv") -> pd.DataFrame:
    files = sorted(glob.glob(str(ROOT / pattern)))
    return pd.concat([pd.read_csv(p) for p in files], ignore_index=True)


def select_lr(df: pd.DataFrame, lrs=LRS) -> pd.DataFrame:
    """Per (seed, N, arm): the learning rate with the lowest validation error, only where EVERY rate has a row."""
    rows = []
    for (seed, n, arm), g in df.groupby(["seed", "n_chains", "arm"]):
        have = {round(float(x), 12) for x in g.lr}
        if not all(round(float(x), 12) in have for x in lrs):
            continue                                          # a missing rate: the cell counts against the arm
        rows.append(g.loc[g.val_risk.idxmin()])
    return pd.DataFrame(rows).reset_index(drop=True)


def references() -> dict:
    """The frozen rows E80 is read against, as Series indexed by (seed, n_chains)."""
    e02 = pd.read_csv(ROOT / "outputs/E02a/capacity.csv")
    e02 = e02[(e02.arm == "em_bp") & (e02.components == 8) & (e02.region == "all")]
    e56 = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(str(ROOT / "outputs/hpc_E56_s*/kernels.csv")))])
    e56 = e56[e56.arm == "energy"].drop_duplicates(["seed", "n_chains"])
    e70 = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(str(ROOT / "outputs/hpc_E70_clean_lap_s*/kernels.csv")))])
    e70 = e70[(e70.arm == "energy_h16") & (e70.failed == 0)].drop_duplicates(["seed", "n_chains"])
    e58 = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(str(ROOT / "outputs/hpc_E58_kern_lap_s*/kernels.csv")))])
    e58 = e58[(e58.arm == "mixture_clean") & (e58.failed == 0)].drop_duplicates(["seed", "n_chains"])
    e03 = pd.read_csv(ROOT / "outputs/E03/confirm.csv")
    e03 = e03[e03.region == "all"]
    idx = ["seed", "n_chains"]
    return {"mixture_em": e02.set_index(idx).risk, "energy_em": e56.set_index(idx).risk_pooled,
            "energy_clean": e70.set_index(idx).risk_pooled, "mixture_clean": e58.set_index(idx).risk_pooled,
            "e03_test_bundle": e03.drop_duplicates("seed").set_index("seed").test_bundle}


def new_kernels(pattern="outputs/hpc_E80_n*/kernels.csv") -> pd.DataFrame:
    files = sorted(glob.glob(str(ROOT / pattern)))
    if not files:
        return pd.DataFrame(columns=["seed", "n_chains", "arm", "risk"])
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    df = df[df.failed == 0].drop_duplicates(["seed", "n_chains", "arm"])
    return df.assign(risk=df.risk_pooled)[["seed", "n_chains", "arm", "risk"]]


# ---------------------------------------------------------------------------------------- gates and verdicts

def gates(df: pd.DataFrame, e03_test_bundle: pd.Series, seeds=SEEDS, sizes=SIZES, arms=ARMS, lrs=LRS) -> dict:
    pair_ok = all(str(b) == str(e03_test_bundle.get(s)) for s, b in zip(df.seed, df.test_bundle))
    have = {(int(s), int(n), a, round(float(lr), 12)) for s, n, a, lr in zip(df.seed, df.n_chains, df.arm, df.lr)}
    want = {(s, n, a, round(float(lr), 12)) for s in seeds for n in sizes for a in arms for lr in lrs}
    return {"G1": bool(pair_ok and len(df) > 0), "G2": want <= have, "missing": sorted(want - have)}


def seed_table(best: pd.DataFrame, seeds=SEEDS, sizes=SIZES, arms=ARMS) -> pd.DataFrame:
    """risk[(arm, N)] by seed, NaN where a cell is missing."""
    t = best.set_index(["arm", "n_chains", "seed"]).risk
    idx = pd.MultiIndex.from_product([arms, sizes, seeds], names=["arm", "n_chains", "seed"])
    return t.reindex(idx).unstack("seed")


def arm_means(tab: pd.DataFrame) -> pd.Series:
    """Seed mean of each (arm, N); NaN unless every seed has a value."""
    return tab.mean(axis=1, skipna=False)


def best_network(means: pd.Series, n: int):
    """(arm, seed-mean error) of the arm with the lowest seed-mean error at N; arms with a missing cell are skipped."""
    m = means.xs(n, level="n_chains").dropna()
    if m.empty:
        return None, float("nan")
    return str(m.idxmin()), float(m.min())


def verdicts(best: pd.DataFrame, refs: dict, seeds=SEEDS, sizes=SIZES, arms=ARMS) -> dict:
    tab = seed_table(best, seeds, sizes, arms)
    means = arm_means(tab)
    em = refs["mixture_em"]
    em_2048 = [float(em.get((s, 2048), np.nan)) for s in seeds]
    em_mean = float(np.mean(em_2048))
    clean_2048 = float(np.mean([float(refs["energy_clean"].get((s, 2048), np.nan)) for s in seeds]))

    # P1: every arm above the mixture learned by EM, in every seed, at N = 2048 (NaN compares False: counts against)
    at = tab.xs(2048, level="n_chains")
    p1 = bool(all(bool(at.loc[a, s] > em_2048[i]) for a in arms for i, s in enumerate(seeds)))

    bests = {n: best_network(means, n) for n in sizes}
    crossing = next((n for n in sizes if np.isfinite(bests[n][1]) and bests[n][1] < em_mean), None)
    complete = all(np.isfinite(bests[n][1]) for n in sizes)
    p2 = bool(complete and crossing in (32768, 131072))
    p3 = bool(np.isfinite(bests[131072][1]) and bests[131072][1] > clean_2048)

    def mean_of(arm, n):
        return float(means.get((arm, n), np.nan))

    w256, w64, mlp = mean_of("window_r4_w256", 32768), mean_of("window_r4_w64", 32768), mean_of("mlp_h128", 32768)
    p4 = bool(FLOOR_R4 < w256 < 0.08)
    p5 = bool(w64 > 0.095)
    p6 = bool(mlp < 0.14)
    return {"P1": p1, "P2": p2, "P3": p3, "P4": p4, "P5": p5, "P6": p6,
            "numbers": {"mixture_em_2048_seed_mean": em_mean, "energy_clean_2048_seed_mean": clean_2048,
                        "best_network": {n: bests[n] for n in sizes}, "crossing_N": crossing,
                        "window_r4_w256_32768": w256, "window_r4_w64_32768": w64, "mlp_h128_32768": mlp},
            "means": means}


def main() -> int:
    df = load_nets()
    refs = references()
    g = gates(df, refs["e03_test_bundle"])
    print(f"G1 pairing with E03's test bundles: {'pass' if g['G1'] else 'FAIL'}")
    print(f"G2 coverage: {'pass' if g['G2'] else 'FAIL'} ({len(g['missing'])} missing cells)")
    for m in g["missing"][:12]:
        print("   missing", m)
    best = select_lr(df)
    v = verdicts(best, refs)
    print({k: ("CONFIRMED" if x else "FALSIFIED") for k, x in v.items() if k.startswith("P")})
    for k, x in v["numbers"].items():
        print(f"  {k}: {x}")
    print(v["means"].unstack("n_chains").round(4).to_string())
    lr_tab = best.groupby(["arm", "n_chains"]).lr.agg(lambda s: ",".join(f"{x:g}" for x in sorted(s)))
    print("selected learning rates:\n" + lr_tab.unstack("n_chains").to_string())
    print("fits ending on the last checkpoint:\n" + best.groupby(["arm", "n_chains"]).at_cap.mean().unstack("n_chains").round(2).to_string())
    return 0 if (g["G1"] and g["G2"]) else 1


if __name__ == "__main__":
    sys.exit(main())
