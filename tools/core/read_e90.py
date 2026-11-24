#!/usr/bin/env python
"""Read E90 (E86's n = 8,192 Laplace cell, EM with four times the budget) against experiments/registry/E90.json.

    python tools/core/e90_dsm.py      # first: the DSM loss of E90's fits (outputs/E90_dsm)
    python tools/core/read_e90.py

Written 24 Nov 2026 after the outputs were fetched and frozen and BEFORE any E90 number was read (the fetch printed only
coverage: 8 seeds, the mixture in capacity.csv, the neural kernel in kernels.csv, no failed row; four log lines of the
running job were seen on 21 Nov, recorded in E90.json). Conventions fixed here:
  * seeds 0-7, paired by seed; the n = 2,048 references are E02a's mixture (C = 8) and E56's neural kernel on the SAME
    seeds 0-7 (both have 16 seeds; the 16-seed median is printed as well, not used by a verdict);
  * "error" = the pooled relative score error of the stored rows (risk for the mixture, risk_pooled for the kernel);
    "excess DSM loss" = E89's excess, from outputs/E89/dsm.csv (n = 2,048) and outputs/E90_dsm/dsm.csv (n = 8,192);
  * a missing or failed row counts against every prediction it enters (wins() treats NaN as a loss);
  * G1: every checkpoint of E90's validation curve at or below E86's caps (mixture 1,200, neural kernel 2,400) equals
    E86's stored value for the same seed and checkpoint within 1e-9 (both are stored rounded, so equal paths give
    exactly 0); a checkpoint present in E86 and missing in E90 is a failure;
  * P1: mixture at 8,192 below E02a's mixture at 2,048 in >= 7 of 8 seeds on the pooled relative error AND on the
    excess DSM loss (both, as worded);
  * P2: a fit "ends on the new cap" when its selected checkpoint equals the new cap (mixture 4,800, neural kernel
    7,200); at most 3 of 8 mixtures and at most 2 of 8 kernels may; the stored at_cap flag and stop_reason are printed
    too (for the kernel at_cap marks the last evaluated checkpoint, which can be an early stop, so it is NOT the test);
  * P3: the neural kernel's seed median (seeds 0-7) of the pooled relative error at 8,192 below E56's at 2,048; the
    same in the excess DSM loss is printed, not used.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from _jgb_review import ROOT, verdict, wins

SEEDS = tuple(range(8))
E86_CAP = {"mixture": 1200, "energy": 2400}
NEW_CAP = {"mixture": 4800, "energy": 7200}


def _curve(s) -> dict[int, float]:
    if not isinstance(s, str) or not s:
        return {}
    return {int(a): float(b) for a, b in (p.split(":") for p in s.split(";"))}


def _mix(path):
    c = pd.read_csv(ROOT / path)
    return c[(c.region == "all") & (c.arm == "em_bp")].drop_duplicates(["seed", "n_chains"]).set_index("seed")


def _ker(path):
    k = pd.read_csv(ROOT / path).drop_duplicates(["seed", "n_chains", "arm"]).copy()
    k.loc[k.failed.fillna(0).astype(int) == 1, "risk_pooled"] = np.nan
    return k.set_index("seed")


def per_seed(s: pd.Series) -> np.ndarray:
    return np.array([float(s.get(i, np.nan)) for i in SEEDS], float)


def gate(m90, k90, m86, k86) -> bool:
    worst, missing = 0.0, 0
    for arm, a, b in (("mixture", m90, m86), ("energy", k90, k86)):
        for s in SEEDS:
            c90 = _curve(a.val_curve.get(s)) if s in a.index else {}
            c86 = _curve(b.val_curve.get(s)) if s in b.index else {}
            for ck, v in c86.items():
                if ck > E86_CAP[arm]:
                    continue
                if ck not in c90:
                    missing += 1
                    continue
                worst = max(worst, abs(c90[ck] - v))
    ok = missing == 0 and worst <= 1e-9
    print(f"  G1 E90 curve = E86 curve up to E86's caps: worst |diff| {worst:.1e}, missing checkpoints {missing} "
          f"-> {'ok' if ok else 'FAIL'}")
    return ok


def main() -> int:
    m90, k90 = _mix("outputs/hpc_E90_n8192/capacity.csv"), _ker("outputs/hpc_E90_n8192/kernels.csv")
    m86, k86 = _mix("outputs/hpc_E86_n8192/capacity.csv"), _ker("outputs/hpc_E86_n8192/kernels.csv")
    e02 = pd.read_csv(ROOT / "outputs/E02a/capacity.csv")
    e02 = e02[(e02.region == "all") & (e02.arm == "em_bp") & (e02.components == 8) & (e02.n_chains == 2048)]
    e02 = e02.drop_duplicates(["seed", "n_chains"]).set_index("seed")
    dsm89 = pd.read_csv(ROOT / "outputs/E89/dsm.csv")
    dsm90 = pd.read_csv(ROOT / "outputs/E90_dsm/dsm.csv")

    def dsm(d, src, arm, n):
        x = d[(d.source == src) & (d.cell == "laplace") & (d.arm == arm) & (d.n_chains == n)]
        return x.drop_duplicates(["seed"], keep="last").set_index("seed").excess

    e56 = dsm89[(dsm89.source == "E56") & (dsm89.cell == "laplace") & (dsm89.arm == "energy") & (dsm89.n_chains == 2048)]
    e56 = e56.drop_duplicates(["seed"], keep="last").set_index("seed")

    print("E90 gate")
    g1 = gate(m90, k90, m86, k86)

    print("E90 predictions")
    mix_rel = wins(per_seed(m90.risk), per_seed(e02.risk))
    mix_dsm = wins(per_seed(dsm(dsm90, "E90", "mixture_em", 8192)), per_seed(dsm(dsm89, "E02a", "mixture_em", 2048)))
    verdict("P1", mix_rel >= 7 and mix_dsm >= 7,
            f"mixture 8192 < E02a 2048: relative error {mix_rel}/8, excess DSM {mix_dsm}/8")

    on_cap = {"mixture": int((per_seed(m90.checkpoint) == NEW_CAP["mixture"]).sum()),
              "energy": int((per_seed(k90.checkpoint) == NEW_CAP["energy"]).sum())}
    verdict("P2", on_cap["mixture"] <= 3 and on_cap["energy"] <= 2,
            f"selected checkpoint = new cap: mixture {on_cap['mixture']}/8 (<= 3), neural kernel {on_cap['energy']}/8 (<= 2)")

    med90, med56 = float(np.median(per_seed(k90.risk_pooled))), float(np.median(per_seed(e56.risk)))
    verdict("P3", np.isfinite(med90) and np.isfinite(med56) and med90 < med56,
            f"neural kernel seed median, relative error: 8192 {med90:.4f} vs E56 2048 {med56:.4f}")

    print(f"\n(gate {'passed' if g1 else 'FAILED'}: verdicts above stand only if the gate passed)")
    print("\nD per seed (seeds 0-7)")
    rows = pd.DataFrame({
        "mix_ck": per_seed(m90.checkpoint), "mix_atcap": per_seed(m90.at_cap.astype(float)),
        "mix_rel_8192": per_seed(m90.risk), "mix_rel_E86": per_seed(m86.risk), "mix_rel_E02a_2048": per_seed(e02.risk),
        "mix_dsm_8192": per_seed(dsm(dsm90, "E90", "mixture_em", 8192)),
        "mix_dsm_2048": per_seed(dsm(dsm89, "E02a", "mixture_em", 2048)),
        "nk_ck": per_seed(k90.checkpoint), "nk_atcap": per_seed(k90.at_cap.astype(float)),
        "nk_rel_8192": per_seed(k90.risk_pooled), "nk_rel_E86": per_seed(k86.risk_pooled), "nk_rel_E56_2048": per_seed(e56.risk),
        "nk_dsm_8192": per_seed(dsm(dsm90, "E90", "energy", 8192)), "nk_dsm_2048": per_seed(e56.excess)}, index=SEEDS)
    with pd.option_context("display.width", 220):
        print(rows.to_string(float_format=lambda v: f"{v:.4g}"))
    print("stop reasons: mixture", dict(m90.stop_reason.value_counts()), "| kernel", dict(k90.stop_reason.value_counts()))
    print(f"E56 at 2048, 16-seed median (not used): relative {float(e56.risk.median()):.4f}, excess DSM {float(e56.excess.median()):.4g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
