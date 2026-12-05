#!/usr/bin/env python
"""The DSM loss of E99's fits (the synthetic calcium ladder; frozen 3 Dec 2026, read 5 Dec with read_e99.py in the relative
score error), by E89's formula from the stored per-level sums: excess = mean_t Delta_t sq_err / M, Bayes loss
= mean_t (1 - Delta_t sq_ref / M), M = 512 test chains x 32 sites (A2: one seed-free test bundle per rung). Every E99 row
(lmmse, the first-order energy kernel, the pair-state kernel, the window CNN, the BiGRU) stores the twelve per-level sums
against the rung's exact oracle, so nothing is retrained or rescored from parameters.

DESCRIPTIVE ONLY, written after the relative-error read of 5 Dec: E99's predictions P1-P5 are worded in the relative error
and keep their verdicts (provisional, G2 failed); nothing here is a prediction.

Check C3 (required, as in e84_dsm.py): every fit has twelve levels, M inferred from sq_ref(t = 3) equals 512 x 32, and the
recomputed pooled relative error equals the stored one to 1e-9.

Writes outputs/E99_dsm/dsm.csv (E89's columns, source "E99", cell = rung) and prints D1-D3 in the excess DSM loss.

    python tools/core/e99_dsm.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e89_dsm_rescore as e89  # noqa: E402

OUT = ROOT / "outputs" / "E99_dsm"
RUNGS = ("R0", "R1", "R2", "R4", "R5")
ARMS = ("energy", "pair", "window", "bigru", "lmmse")
SIZES = (32, 128, 512, 2048)
M_EXPECTED = 512 * 32


def load() -> pd.DataFrame:
    k = pd.concat([pd.read_csv(ROOT / "outputs" / f"hpc_E99_kern_{r}" / "kernels.csv") for r in RUNGS], ignore_index=True)
    n = pd.concat([pd.read_csv(ROOT / "outputs" / f"hpc_E99_nets_{r}" / "nets.csv") for r in RUNGS], ignore_index=True)
    rows = pd.concat([k, n], ignore_index=True)
    return rows[rows.failed.fillna(0) == 0]


def g2_diagnosis() -> None:
    """Why G2 failed (read_e99: R0 vs E84 calcium_a, relative differences 0.056-0.114 against 5e-2): compare the fitted
    energy kernels themselves. Identical theta and checkpoint mean the fits are E84's and only the test bundle differs
    (A2: one seed-free bundle of 512 chains per rung; lmmse from a 4,000-chain Monte Carlo covariance)."""
    k84 = pd.concat([pd.read_csv(p) for p in sorted((ROOT / "outputs").glob("hpc_E84_kern_*/kernels.csv"))],
                    ignore_index=True)
    k84 = k84[(k84.chain == "calcium_a") & (k84.arm == "energy")].drop_duplicates(["seed", "n_chains"], keep="last")
    k99 = pd.read_csv(ROOT / "outputs" / "hpc_E99_kern_R0" / "kernels.csv")
    k99 = k99[k99.arm == "energy"].drop_duplicates(["seed", "n_chains"], keep="last")
    m = k84.merge(k99, on=["seed", "n_chains"], suffixes=("_84", "_99"))
    th = [float(np.max(np.abs(np.array(str(a).split(";"), float) - np.array(str(b).split(";"), float))))
          for a, b in zip(m.theta_84, m.theta_99)]
    same = (m.checkpoint_84 == m.checkpoint_99).values
    th = np.array(th)
    rel = ((m.risk_pooled_99 - m.risk_pooled_84).abs() / m.risk_pooled_84).values
    diff = m.loc[~same, ["seed", "n_chains", "checkpoint_84", "checkpoint_99"]].to_dict("records")
    print(f"\nG2 diagnosis: {len(m)} R0 energy fits shared with E84 (n {sorted(m.n_chains.unique())}, 8 seeds); same "
          f"checkpoint selected in {int(same.sum())}/{len(m)}, and there max |theta_99 - theta_84| = {th[same].max():.1e} "
          f"(the same fit); other checkpoint (E99's validation bundle differs, A2): {diff}. Relative error differs by "
          f"{rel[same].min():.3f}-{rel[same].max():.3f} on the identical fits: the test bundle alone.")


def main() -> int:
    rows = load()
    levels = e89._per_level(rows, "E99", cell_col="chain")
    dsm = e89.dsm_table(levels)
    key = ["cell", "arm", "seed", "n_chains"]
    stored = rows.rename(columns={"chain": "cell"}).drop_duplicates(key).set_index(key).risk_pooled
    got = dsm.set_index(key).risk
    c3 = float(((got - stored.reindex(got.index)).abs() / stored.reindex(got.index)).max())
    m_ok = bool((levels.M == M_EXPECTED).all())
    ok = bool((dsm.levels == 12).all()) and c3 <= 1e-9 and len(dsm) == len(stored) and m_ok
    print(f"C3 {len(dsm)} fits: levels {sorted(dsm.levels.unique())}, M {sorted(levels.M.unique())} (expected "
          f"{M_EXPECTED}), worst |pooled recomputed - stored| / stored {c3:.1e} -> {'pass' if ok else 'FAIL'}")
    if not ok:
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    dsm.to_csv(OUT / "dsm.csv", index=False)
    print(f"wrote {(OUT / 'dsm.csv').relative_to(ROOT)}: {len(dsm)} fits")

    bayes = dsm.groupby("cell").bayes.median()
    med = dsm.groupby(["cell", "arm", "n_chains"]).excess.median()
    print("\nD1 excess DSM loss (x 1e-3), seed medians; Bayes loss per rung in the header")
    for r in RUNGS:
        t = pd.DataFrame({a: [1e3 * med[(r, a, s)] for s in SIZES] for a in ARMS}, index=pd.Index(SIZES, name="n"))
        print(f"{r}  (Bayes {bayes[r]:.4f})\n{t.to_string(float_format=lambda v: f'{v:8.3f}')}")
    print("\nD2 bias floor: excess at n = 2048 / excess at n = 512 (seed medians of per-seed ratios)")
    piv = dsm.pivot_table(index=["cell", "arm", "seed"], columns="n_chains", values="excess")
    fl = (piv[2048] / piv[512]).groupby(["cell", "arm"]).median().unstack()[list(ARMS)]
    print(fl.to_string(float_format=lambda v: f"{v:6.2f}"))
    print("\nD3 seeds (of 8) in which each arm has the lowest excess, per rung and n (lmmse included)")
    p2 = dsm.pivot_table(index=["cell", "n_chains", "seed"], columns="arm", values="excess")[list(ARMS)]
    best = p2.idxmin(axis=1)
    cnt = best.groupby(["cell", "n_chains"]).value_counts().unstack(fill_value=0).reindex(columns=list(ARMS), fill_value=0)
    print(cnt.to_string())
    g2_diagnosis()
    print("\nD4 excess of the first-order energy kernel relative to its R0 value, seed medians (misspecification cost)")
    e = dsm[dsm.arm == "energy"].pivot_table(index=["n_chains", "seed"], columns="cell", values="excess")
    print((e[list(RUNGS)].div(e["R0"], axis=0)).groupby("n_chains").median().to_string(float_format=lambda v: f"{v:6.2f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
