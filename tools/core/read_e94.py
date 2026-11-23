#!/usr/bin/env python
"""E94 reader: gates G1-G2 and predictions P1-P4 as worded in experiments/registry/E94.json.

Written and committed BEFORE the E94 outputs were fetched (22-23 Nov 2026). Conventions fixed here, before any number is seen:
  * "passes the CNN's final excess" = excess <= the window CNN's excess at 32,000 steps, same seed;
  * "within u updates" = the best (lowest) excess among checkpoints with updates <= u (an EM run that converged early
    saves fewer checkpoints; its last saved state is then the converged one and is included);
  * a seed with no usable window@32000 row, or with a failed/missing row where the claim needs one, counts against;
  * P4's median is over the seeds that have both window@8000 and window@32000 (missing seeds listed, not dropped silently).
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEEDS = tuple(range(16))
ARMS = ("mixture_em", "energy_em", "energy_clean", "mlp", "window", "transformer")
NEED = {"mixture_em": 12, "energy_em": 13, "energy_clean": 16, "mlp": 9, "window": 9, "transformer": 9}  # ladders (max rows)


def load() -> pd.DataFrame:
    fs = sorted(glob.glob(str(ROOT / "outputs" / "hpc_E94_s*" / "rows.csv")))
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    return d.drop_duplicates(["seed", "arm", "checkpoint"], keep="last")


def final_cnn(d: pd.DataFrame, seed: int) -> float:
    x = d[(d.seed == seed) & (d.arm == "window") & (d.updates == 32000) & (d.failed == 0)]
    return float(x.excess.iloc[0]) if len(x) else float("nan")


def best_within(d: pd.DataFrame, seed: int, arm: str, upd: int) -> float:
    x = d[(d.seed == seed) & (d.arm == arm) & (d.updates <= upd) & (d.failed == 0)]
    return float(x.excess.min()) if len(x) else float("nan")


def wins(d: pd.DataFrame, arm: str, upd: int) -> list[int]:
    out = []
    for s in SEEDS:
        ref, v = final_cnn(d, s), best_within(d, s, arm, upd)
        if np.isfinite(ref) and np.isfinite(v) and v <= ref:
            out.append(s)
    return out


def main() -> None:
    d = load()
    # G1: completeness -- 16 seeds, every arm present, no failed row
    have = sorted(set(d.seed))
    nfail = int((d.failed == 1).sum())
    miss = [s for s in SEEDS if s not in have]
    print(f"G1 seeds present: {len(have)}/16 (missing {miss}); failed rows: {nfail}")
    for a in ARMS:
        per = d[d.arm == a].groupby("seed").size()
        short = {int(s): int(n) for s, n in per.items() if n < NEED[a]}
        nomiss = [s for s in SEEDS if s not in per.index]
        print(f"   {a:13s} rows/seed max {NEED[a]}: fewer than max in {short or 'none'}; no rows at all in {nomiss or 'none'}")
    # G2: one test bundle per seed => the Bayes loss is the same for every row of a seed
    spread = d.groupby("seed").bayes.agg(lambda x: float(x.max() - x.min())).max()
    print(f"G2 Bayes loss constant within a seed: worst spread {spread:.2e} -> {'pass' if spread <= 1e-9 else 'FAIL'}")

    res = {}
    w1 = wins(d, "mixture_em", 40)
    res["P1"] = len(w1) >= 12
    w2 = wins(d, "energy_em", 800)
    res["P2"] = len(w2) >= 12
    w3 = wins(d, "energy_clean", 400)
    res["P3"] = len(w3) >= 12
    print(f"\nP1 mixture<=CNN final within 40 EM its: {len(w1)}/16 (need 12)  seeds {w1}")
    print(f"P2 energy_em within 800 Adam steps:      {len(w2)}/16 (need 12)  seeds {w2}")
    print(f"P3 energy_clean within 400 Adam steps:   {len(w3)}/16 (need 12)  seeds {w3}")
    r = []
    for s in SEEDS:
        a = d[(d.seed == s) & (d.arm == "window") & (d.updates == 8000) & (d.failed == 0)].excess
        b = final_cnn(d, s)
        if len(a) and np.isfinite(b):
            r.append(float(a.iloc[0]) / b - 1.0)
    med = float(np.median(r)) if r else float("nan")
    res["P4"] = bool(r) and med >= 0.05
    print(f"P4 median(window@8000 / window@32000 - 1) = {med:.3f} over {len(r)} seeds (need >= 0.05)")
    print({p: ("CONFIRMED" if v else "FALSIFIED") for p, v in res.items()})

    # D1/D2: median excess per arm and checkpoint, and the final excess of every arm
    print("\nD1 median excess over seeds (n seeds with a usable row) by arm and updates")
    for a in ARMS:
        t = d[(d.arm == a) & (d.failed == 0)].groupby("updates").excess.agg(["median", "count"])
        print(f"\n{a}\n{t.to_string(float_format=lambda v: f'{v:.4g}')}")
    print("\nD2 final checkpoint per arm (seed median excess, DSM, Bayes)")
    rows = []
    for a in ARMS:
        x = d[(d.arm == a) & (d.failed == 0)]
        last = x.sort_values("updates").groupby("seed").tail(1)
        rows.append((a, int(last.updates.median()), last.excess.median(), last.dsm.median(), last.bayes.median(), len(last)))
    print(pd.DataFrame(rows, columns=["arm", "updates(med)", "excess", "dsm", "bayes", "seeds"]).to_string(index=False))


if __name__ == "__main__":
    main()
