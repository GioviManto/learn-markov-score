#!/usr/bin/env python
"""E101 -- the predeclared read (experiments/registry/E101.json, amendment of 22 Dec 2026): G1-G3, P1-P5, D1-D5.

A two-dimensional latent state, calcium c driving the observed indicator a. Synthetic two-stage calcium (S90, S98; seeds 0-3;
n 64, 256, 512): the 2-D latent kernel (latmix, latenergy), the pair-state kernel (pair) and the first-order energy kernel
(energy1) against the exact score. Real calcium (datasets 2, 4, 9, 7, 10; E96's splits): latmix and latenergy against E97's
pair-state and E96's first-order energy kernels, by E88's test DSM loss.

Written on 22 Dec 2026 BEFORE any E101 output existed (the job had not been submitted).

Inputs (frozen): outputs/hpc_E101/{synth.csv, real.csv, check.csv, timing.csv}; outputs/hpc_E97_kern_*/kernels.csv (pair);
outputs/hpc_E96_kern_{a,b}/kernels.csv (energy).

Conventions fixed here, before the data:
  * Synthetic: one row per fit (risk_pooled, the relative score error; dsm_mean, the test DSM loss). A FAILED fit is NaN.
    "Seed median" is the median over seeds 0-3, NaN unless all four are finite. A per-seed comparison with a NaN side fails.
  * The oracle's DSM loss (P1's floor) is the floor row's oracle_dsm of each setting.
  * Real: one value per (dataset, seed, n, arm), the level -1 DSM row with failed == 0 (E96/E97's tables: duplicates keep
    the last); per (dataset, n) the mean over seeds 0-3, NaN unless all four are finite.
  * Exit status 1 if G1 fails or an input is missing. G2, G3 and the predictions print verdicts and do not set it.

    PYTHONPATH=src python tools/core/read_e101.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _jgb_review import ROOT, verdict  # noqa: E402

SETTINGS = ("S90", "S98")
SEEDS = (0, 1, 2, 3)
SYN_SIZES = (64, 256, 512)
SYN_ARMS = ("latmix", "latenergy", "pair", "energy1")
DATASETS = (2, 4, 9, 7, 10)
SECOND, FIRST = (2, 4, 9), (7, 10)
REAL_SIZES = (64, 256, 512)
REAL_ARMS = ("latmix", "latenergy")
N_READ, N_REAL = 512, 256
G1_TOL, G2_TOL, P5_LIMIT = 1e-2, 1e-6, 40.0


class Data:
    def __init__(self, out: Path):
        d = out / "hpc_E101"
        need = [d / f for f in ("synth.csv", "real.csv", "check.csv", "timing.csv")]
        missing = [str(p) for p in need if not p.exists()]
        e97 = sorted(out.glob("hpc_E97_kern_*/kernels.csv"))
        e96 = [out / f"hpc_E96_kern_{p}" / "kernels.csv" for p in ("a", "b")]
        if not e97:
            missing.append(str(out / "hpc_E97_kern_*/kernels.csv"))
        missing += [str(p) for p in e96 if not p.exists()]
        if missing:
            print("missing input: " + ", ".join(missing))
            raise SystemExit(1)
        s = pd.read_csv(d / "synth.csv")
        s["failed"] = s["failed"].fillna(0).astype(int) if "failed" in s else 0
        s = s.drop_duplicates(["setting", "seed", "n_chains", "arm"], keep="last").copy()
        for c in ("risk_pooled", "dsm_mean"):
            s.loc[s.failed == 1, c] = np.nan
        self.syn = s
        self.check = pd.read_csv(d / "check.csv")
        self.timing = pd.read_csv(d / "timing.csv")
        self.real_raw = pd.read_csv(d / "real.csv")
        self.real_raw["failed"] = self.real_raw["failed"].fillna(0).astype(int) if "failed" in self.real_raw else 0
        self.real = self._table(self.real_raw)
        self.e97 = self._table(pd.concat([pd.read_csv(p) for p in e97], ignore_index=True))
        self.e96 = self._table(pd.concat([pd.read_csv(p) for p in e96], ignore_index=True))

    @staticmethod
    def _table(k: pd.DataFrame) -> pd.Series:
        k = k.copy()
        k["failed"] = k["failed"].fillna(0).astype(int) if "failed" in k else 0
        x = k[(k.metric == "dsm") & (k.level == -1) & (k.failed == 0)]
        x = x.drop_duplicates(["dataset", "seed", "n_req", "arm"], keep="last")
        return x.set_index(["dataset", "seed", "n_req", "arm"])["value"]

    def syn_vals(self, setting, n, arm, col="risk_pooled") -> np.ndarray:
        r = self.syn[(self.syn.setting == setting) & (self.syn.n_chains == n) & (self.syn.arm == arm)].set_index("seed")[col]
        return np.array([float(r.get(s, np.nan)) for s in SEEDS])

    def floor(self, setting, col) -> float:
        r = self.syn[(self.syn.setting == setting) & (self.syn.arm == "floor")]
        return float(r[col].iloc[0]) if len(r) == 1 and np.isfinite(r[col].iloc[0]) else float("nan")

    @staticmethod
    def seed_mean(tab: pd.Series, ds, n, arm) -> float:
        v = [float(tab.get((ds, s, n, arm), np.nan)) for s in SEEDS]
        return float(np.mean(v)) if np.all(np.isfinite(v)) else float("nan")


def _med(v) -> float:
    v = np.asarray(v, float)
    return float(np.median(v)) if np.all(np.isfinite(v)) else float("nan")


def gates(D: Data) -> bool:
    ok = True
    for st in SETTINGS:
        c = D.check[(D.check.setting == st) & (D.check.failed.fillna(0) == 0)]
        v = float(np.sqrt(c.sq_err.sum() / c.sq_ref.sum())) if len(c) == 12 else float("nan")
        good = bool(np.isfinite(v) and v < G1_TOL)
        ok &= good
        g = (c.grid.iloc[0], c.ref_grid.iloc[0]) if len(c) else ("?", "?")
        print(f"G1 {st}: {g[0]} against {g[1]} on the first 64 test chains, pooled relative difference {v:.2e} "
              f"(< 1e-2, {len(c)}/12 levels) -> {'PASS' if good else 'FAIL'}")
    lat = pd.concat([D.syn[D.syn.arm == "latmix"][["max_ll_drop", "failed"]],
                     _real_rows(D, "latmix")], ignore_index=True)
    fin = lat[lat.failed == 0]
    worst = float(fin.max_ll_drop.max()) if len(fin) else float("nan")
    g2 = bool(len(fin) and np.isfinite(worst) and worst <= G2_TOL)
    print(f"G2 latmix EM monotone: largest per-site log-likelihood drop {worst:.2e} over {len(fin)} fits (<= 1e-6) -> "
          f"{'PASS' if g2 else 'FAIL'}")
    return ok


def _real_rows(D: Data, arm) -> pd.DataFrame:
    r = D.real_raw[(D.real_raw.arm == arm) & (D.real_raw.level == -1)]
    return r[["max_ll_drop", "failed"]] if len(r) and "max_ll_drop" in r else pd.DataFrame(columns=["max_ll_drop", "failed"])


def coverage(D: Data) -> bool:
    tot = bad = 0
    for st in SETTINGS:
        for n in SYN_SIZES:
            for a in SYN_ARMS:
                v = D.syn_vals(st, n, a)
                tot += len(v); bad += int((~np.isfinite(v)).sum())
        tot += 1; bad += int(not np.isfinite(D.floor(st, "risk_pooled")))
    rt = rb = 0
    for ds in DATASETS:
        for n in REAL_SIZES:
            for a in REAL_ARMS:
                for s in SEEDS:
                    rt += 1; rb += int(not np.isfinite(float(D.real.get((ds, s, n, a), np.nan))))
    good = bad == 0 and rb == 0
    print(f"G3 coverage: synthetic {tot - bad}/{tot}, real {rt - rb}/{rt} registered cells present and finite -> "
          f"{'PASS' if good else 'FAIL'}")
    return good


def p1(D: Data) -> bool:
    ok, parts = True, []
    for st in SETTINGS:
        dsm, floor = _med(D.syn_vals(st, N_READ, "latmix", "dsm_mean")), D.floor(st, "oracle_dsm")
        a = bool(np.isfinite(dsm) and np.isfinite(floor) and dsm <= 1.5 * floor)
        lm, pr = D.syn_vals(st, N_READ, "latmix"), D.syn_vals(st, N_READ, "pair")
        wins = int(np.sum(lm < pr))                     # NaN on either side compares False
        b = wins >= 3
        ok &= a and b
        parts.append(f"{st}: DSM {dsm:.4f} vs 1.5 x oracle {1.5 * floor:.4f} ({'ok' if a else 'no'}); "
                     f"latmix below pair in {wins}/4 seeds ({'ok' if b else 'no'})")
    return verdict("P1", ok, f"n = {N_READ} | " + "; ".join(parts))


def p2(D: Data) -> bool:
    ok, parts = True, []
    for st in SETTINGS:
        pr, e1 = D.syn_vals(st, N_READ, "pair"), D.syn_vals(st, N_READ, "energy1")
        wins = int(np.sum(pr < e1))
        ok &= wins == 4
        parts.append(f"{st}: pair below energy1 in {wins}/4 seeds")
    return verdict("P2", ok, f"n = {N_READ} | " + "; ".join(parts))


def p3(D: Data) -> bool:
    hits, parts = 0, []
    for ds in SECOND:
        lm, pr = D.seed_mean(D.real, ds, N_REAL, "latmix"), D.seed_mean(D.e97, ds, N_REAL, "pair")
        h = bool(np.isfinite(lm) and np.isfinite(pr) and lm < pr)
        hits += h
        parts.append(f"d{ds}: latmix {lm:.5f} vs pair {pr:.5f} ({'below' if h else 'not below'})")
    return verdict("P3", hits >= 2, f"n = {N_REAL}, {hits}/3 below (need 2) | " + "; ".join(parts))


def p4(D: Data) -> bool:
    ok, parts = True, []
    for ds in FIRST:
        lm, en = D.seed_mean(D.real, ds, N_REAL, "latmix"), D.seed_mean(D.e96, ds, N_REAL, "energy")
        h = bool(np.isfinite(lm) and np.isfinite(en) and lm >= 0.97 * en)
        ok &= h
        parts.append(f"d{ds}: latmix {lm:.5f} vs 0.97 x energy {0.97 * en:.5f} ({'ok' if h else 'below'})")
    return verdict("P4", ok, f"n = {N_REAL} | " + "; ".join(parts))


def p5(D: Data) -> bool:
    t = D.timing.set_index("bp").sec_per_chain_site
    lat, pr = float(t.get("latent2", np.nan)), float(t.get("pair", np.nan))
    ratio = lat / pr
    ok = bool(np.isfinite(ratio) and ratio < P5_LIMIT)
    return verdict("P5", ok, f"2-D BP {lat:.2e} s / pair-state BP {pr:.2e} s per chain-site = {ratio:.2f} (< 40)")


def descriptive(D: Data) -> None:
    print("\nD2 synthetic, seed medians: relative score error | test DSM loss")
    for st in SETTINGS:
        print(f"  {st}: oracle DSM {D.floor(st, 'oracle_dsm'):.5f}; D4 grid floor (true kernel at the arms' grid) "
              f"{D.floor(st, 'risk_pooled'):.4f}")
        for a in SYN_ARMS:
            row = "  ".join(f"n={n}: {_med(D.syn_vals(st, n, a)):.4f} | {_med(D.syn_vals(st, n, a, 'dsm_mean')):.5f}"
                            for n in SYN_SIZES)
            print(f"    {a:9s} {row}")
    print("\nD1 learned d (generating 0.65), seed medians")
    for st in SETTINGS:
        for a in ("latmix", "latenergy"):
            print(f"  {st} {a:9s} " + "  ".join(f"n={n}: {_med(D.syn_vals(st, n, a, 'd')):.3f}" for n in SYN_SIZES))
    print("\nD3 seconds per EM iteration, seed medians at the largest n")
    for st in SETTINGS:
        print(f"  {st}: " + "  ".join(f"{a} {_med(D.syn_vals(st, N_READ, a, 'sec_per_iter')):.1f}" for a in SYN_ARMS))
    print("\nD5 real, seed-mean test DSM loss: latmix | latenergy | E97 pair | E96 energy")
    for ds in DATASETS:
        for n in REAL_SIZES:
            v = [D.seed_mean(D.real, ds, n, "latmix"), D.seed_mean(D.real, ds, n, "latenergy"),
                 D.seed_mean(D.e97, ds, n, "pair"), D.seed_mean(D.e96, ds, n, "energy")]
            print(f"  d{ds:<2} n={n:>3}: " + " | ".join(f"{x:.5f}" for x in v))
    s = D.syn[D.syn.arm.isin(["latmix", "latenergy"])]
    print(f"\nEM (synthetic 2-D fits): {int((s.stalled_at >= 0).sum())} stalled before the cap, "
          f"{int(s.rejected.fillna(0).sum())} rejected proposals in all")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    out = Path(ap.parse_args(argv).outputs)
    D = Data(out)
    ok = gates(D)
    coverage(D)
    print("\nPredictions")
    for f in (p1, p2, p3, p4, p5):
        f(D)
    descriptive(D)
    if not ok:
        print("\n(G1 FAILED: the verdicts are not readings)")
        return 1
    print("\n(gate passed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
