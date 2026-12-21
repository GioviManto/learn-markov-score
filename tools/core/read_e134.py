#!/usr/bin/env python
"""E134 — the predeclared read (experiments/registry/E134.json): gates G1-G4, predictions P1-P18 (P9-P12 and the nk1w,
nk1em arms: amendment of 21 Dec 2026; P13-P15 and the nk2w, nk2em arms at s = 20, 50: second amendment; their s = 10
cells and P16-P18: third amendment, same day).

Input (frozen): outputs/hpc_E134/e134.csv, one row per (step s, seed, arm, sampler) with ';'-joined lists over the lags
m (in steps; the lag in samples is m s): S2, F4, acf_abs, ...  Lags are matched by their length in samples (1.07 tau_eta
= 10 samples, 5.36 = 50, 10.7 = 100, 16.1 = 150, 32.1 = 300, 53.6 = 500). Ratios are per seed, against that seed's data
row at the same step. A missing or failed row counts against every gate and prediction it enters.
Exit status 1 if a gate fails or the input is missing, else 0; predictions are printed CONFIRMED / FALSIFIED.

    PYTHONPATH=src python tools/core/read_e134.py [--outputs DIR]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEEDS = tuple(range(8))
STEPS = (10, 20, 50)
CHAIN_ARMS = ("nk1", "nk2", "nk1w", "nk1em", "boot1", "boot2", "boot3", "ar1", "ar2")
DIFF_ARMS = ("nk1", "nk2", "nk1w", "nk1em")          # also the fitted arms of G2
PAIR_WINDOW_ARMS, PAIR_EM_STEPS, COARSE = ("nk2w", "nk2em"), (10, 20, 50), (20, 50)
SD_REF = 1.747


class Rows:
    def __init__(self, df):
        self.r = {}
        for _, x in df.iterrows():
            self.r[(int(x["step"]), int(x["seed"]), str(x["arm"]), str(x["sampler"]))] = x

    def get(self, s, seed, arm, sampler):
        x = self.r.get((s, seed, arm, sampler))
        if x is None or int(x.get("failed", 0) or 0) != 0 or not isinstance(x.get("S2"), str):
            return None
        return x

    def at(self, s, seed, arm, sampler, col, samples):
        """Value of list column `col` at the lag of `samples` samples, or None."""
        x = self.get(s, seed, arm, sampler)
        if x is None:
            return None
        m = np.array(str(x["m"]).split(";"), dtype=int) * s
        v = np.array(str(x[col]).split(";"), dtype=float)
        hit = np.flatnonzero(m == samples)
        return float(v[hit[0]]) if len(hit) else None

    def lags(self, s, seed, arm, sampler):
        x = self.get(s, seed, arm, sampler)
        return None if x is None else np.array(str(x["m"]).split(";"), dtype=int) * s


def ratio(R, s, seed, a, sa, b, sb, col, samples):
    u, v = R.at(s, seed, a, sa, col, samples), R.at(s, seed, b, sb, col, samples)
    return None if u is None or v is None or v == 0 else u / v


def count(flags):
    return sum(1 for f in flags if f)


def gates(R, df):
    out = {}
    g1 = []
    for seed in SEEDS:
        x = R.get(10, seed, "data", "data")
        f4 = R.at(10, seed, "data", "data", "F4", 10)
        g1.append(x is not None and abs(float(x["sd_train"]) / SD_REF - 1) <= 0.03 and f4 is not None and 15 <= f4 <= 24)
    out["G1"] = (all(g1), f"{count(g1)}/8 seeds: training sd within 3% of {SD_REF} and data F4(1.07 tau_eta) in [15, 24]")
    g2 = []
    for s in STEPS:
        for seed in SEEDS:
            for arm in DIFF_ARMS + (PAIR_WINDOW_ARMS if s in PAIR_EM_STEPS else ()):
                x = R.get(s, seed, arm, "chain")
                g2.append(x is not None and np.isfinite(float(x["val_nll"])) and int(x["checkpoint"]) > 0)
    out["G2"] = (all(g2), f"{count(g2)}/{len(g2)} kernel fits finite with checkpoint > 0")
    g3 = [(r := ratio(R, 10, seed, "boot1", "chain", "data", "data", "S2", 50)) is not None and 0.45 <= r <= 0.75
          for seed in SEEDS]
    out["G3"] = (count(g3) >= 6, f"{count(g3)}/8 seeds: boot1 S2/data at 5.36 tau_eta in [0.45, 0.75] (need 6)")
    g4 = []
    for s in STEPS:
        for seed in SEEDS:
            pw = PAIR_WINDOW_ARMS if s in PAIR_EM_STEPS else ()
            keys = ([("data", "data")] + [(a, "chain") for a in CHAIN_ARMS + pw]
                    + [(a, "diffusion") for a in DIFF_ARMS + pw])
            for arm, sampler in keys:
                x = R.get(s, seed, arm, sampler)
                ok = x is not None and all(np.all(np.isfinite(np.array(str(x[c]).split(";"), dtype=float)))
                                           for c in ("S2", "F4"))
                g4.append(ok)
    out["G4"] = (all(g4), f"{count(g4)}/{len(g4)} rows present with finite S2 and F4")
    return out


def within(v, lo, hi):
    return v is not None and lo <= v <= hi


def diffusion_matches_chain(R, s, arm, tol):
    """Per seed: diffusion S2 within tol of the same kernel's chain S2 at one step and at the lag nearest 50 samples."""
    f = []
    for sd in SEEDS:
        lg = R.lags(s, sd, arm, "diffusion")
        if lg is None:
            f.append(False)
            continue
        near = int(lg[np.argmin(np.abs(lg - 50))])
        f.append(all(within(ratio(R, s, sd, arm, "diffusion", arm, "chain", "S2", L), 1 - tol, 1 + tol)
                     for L in (s, near)))
    return f


def predictions(R):
    P = {}
    f = [all(within(ratio(R, 10, sd, "nk1", "chain", "data", "data", "F4", L), 0.85, 1.15) for L in (10, 50, 100))
         for sd in SEEDS]
    P["P1"] = (count(f) >= 6, f"{count(f)}/8 seeds (need 6)")
    f = [within(ratio(R, 10, sd, "nk1", "chain", "data", "data", "S2", 50), 0.45, 0.75) for sd in SEEDS]
    P["P2"] = (count(f) >= 7, f"{count(f)}/8 seeds (need 7)")
    f = [within(ratio(R, 10, sd, "nk2", "chain", "data", "data", "S2", 150), 1.2, np.inf) for sd in SEEDS]
    P["P3"] = (count(f) >= 7, f"{count(f)}/8 seeds (need 7)")
    f = [within(R.at(10, sd, "nk1", "chain", "acf_abs", 50), -np.inf, 0.15)
         and within(R.at(10, sd, "nk2", "chain", "acf_abs", 50), -np.inf, 0.15)
         and within(R.at(10, sd, "data", "data", "acf_abs", 50), 0.2, np.inf) for sd in SEEDS]
    P["P4"] = (count(f) == 8, f"{count(f)}/8 seeds (need 8)")
    ok5, txt = True, []
    for s in STEPS:
        for arm, tol in (("nk1", 0.05), ("nk2", 0.15)):
            f = diffusion_matches_chain(R, s, arm, tol)
            ok5 &= count(f) >= 7
            txt.append(f"s={s} {arm} {count(f)}/8")
    P["P5"] = (ok5, ", ".join(txt) + " (need 7 each)")
    f1 = [all(within(ratio(R, 10, sd, "nk1", "chain", "boot1", "chain", c, L), 0.9, 1.1) for c in ("S2", "F4")
              for L in (10, 50, 100)) for sd in SEEDS]
    f2 = [all(within(ratio(R, 10, sd, "nk2", "chain", "boot2", "chain", c, L), 0.85, 1.15) for c in ("S2", "F4")
              for L in (10, 50, 100)) for sd in SEEDS]
    P["P6"] = (count(f1) >= 6 and count(f2) >= 6, f"nk1~boot1 {count(f1)}/8, nk2~boot2 {count(f2)}/8 (need 6 each)")
    f = []
    for sd in SEEDS:
        lg = R.lags(50, sd, "nk1", "chain")
        f.append(lg is not None and all(
            within(ratio(R, 50, sd, "nk1", "chain", "data", "data", "S2", int(L)), 0.9, 1.1)
            and within(ratio(R, 50, sd, "nk1", "chain", "data", "data", "F4", int(L)), 0.85, 1.15)
            for L in lg if L <= 500))
    P["P7"] = (count(f) >= 6, f"{count(f)}/8 seeds (need 6)")
    f = []
    for sd in SEEDS:
        lg = R.lags(10, sd, "boot3", "chain")
        f.append(lg is not None and all(within(ratio(R, 10, sd, "boot3", "chain", "data", "data", "S2", int(L)), 0.75, 1.25)
                                        for L in lg if L <= 300))
    P["P8"] = (count(f) >= 6, f"{count(f)}/8 seeds (need 6)")
    f = [all(within(ratio(R, 10, sd, "nk1em", "chain", "nk1w", "chain", "S2", L), 0.9, 1.1) for L in (10, 50, 100))
         for sd in SEEDS]
    P["P9"] = (count(f) >= 6, f"{count(f)}/8 seeds (need 6)")
    f = [within(ratio(R, 10, sd, "nk1em", "chain", "nk1w", "chain", "F4", 10), -np.inf, 0.85 - 1e-12) for sd in SEEDS]
    P["P10"] = (count(f) >= 6, f"{count(f)}/8 seeds (need 6)")
    f = []
    for sd in SEEDS:
        lg = R.lags(50, sd, "nk1em", "chain")
        f.append(lg is not None and all(
            within(ratio(R, 50, sd, "nk1em", "chain", "nk1w", "chain", "S2", int(L)), 0.9, 1.1)
            and within(ratio(R, 50, sd, "nk1em", "chain", "nk1w", "chain", "F4", int(L)), 0.85, 1.15)
            for L in lg if L <= 500))
    P["P11"] = (count(f) >= 6, f"{count(f)}/8 seeds (need 6)")
    ok12, txt = True, []
    for s in STEPS:
        for arm in ("nk1w", "nk1em"):
            f = diffusion_matches_chain(R, s, arm, 0.05)
            ok12 &= count(f) >= 7
            txt.append(f"s={s} {arm} {count(f)}/8")
    P["P12"] = (ok12, ", ".join(txt) + " (need 7 each)")

    def em_vs_clean(s, col, lo, hi):
        f = []
        for sd in SEEDS:
            lg = R.lags(s, sd, "nk2em", "chain")
            f.append(lg is not None and all(within(ratio(R, s, sd, "nk2em", "chain", "nk2w", "chain", col, int(L)), lo, hi)
                                            for L in lg if L <= 500))
        return f
    c = {s: count(em_vs_clean(s, "S2", 0.85, 1.15)) for s in COARSE}
    P["P13"] = (all(v >= 6 for v in c.values()), ", ".join(f"s={s} {v}/8" for s, v in c.items()) + " (need 6 each)")
    f = em_vs_clean(50, "F4", 0.85, 1.15)
    P["P14"] = (count(f) >= 6, f"{count(f)}/8 seeds (need 6)")
    ok15, txt = True, []
    for s in COARSE:
        for arm in PAIR_WINDOW_ARMS:
            f = diffusion_matches_chain(R, s, arm, 0.15)
            ok15 &= count(f) >= 7
            txt.append(f"s={s} {arm} {count(f)}/8")
    P["P15"] = (ok15, ", ".join(txt) + " (need 7 each)")
    f = [all(within(ratio(R, 10, sd, "nk2em", "chain", "nk2w", "chain", "S2", L), 0.85, 1.15) for L in (10, 50, 100))
         for sd in SEEDS]
    P["P16"] = (count(f) >= 6, f"{count(f)}/8 seeds (need 6)")
    f = [within(ratio(R, 10, sd, "nk2em", "chain", "nk2w", "chain", "F4", 10), -np.inf, 0.85 - 1e-12) for sd in SEEDS]
    P["P17"] = (count(f) >= 6, f"{count(f)}/8 seeds (need 6)")
    f2 = {a: count(diffusion_matches_chain(R, 10, a, 0.15)) for a in PAIR_WINDOW_ARMS}
    P["P18"] = (all(v >= 7 for v in f2.values()), ", ".join(f"{a} {v}/8" for a, v in f2.items()) + " (need 7 each)")
    return P


def summary(R):
    """Seed medians [min, max] of the ratios the note's section 4 quotes, at s = 10."""
    print("\nseed medians [min, max], s = 10 (lag in tau_eta):")
    for arm in ("nk1", "nk1w", "nk1em", "nk2", "boot1", "boot2", "boot3", "ar2"):
        parts = []
        for col, L in (("F4", 10), ("F4", 50), ("S2", 50), ("S2", 150)):
            v = [ratio(R, 10, sd, arm, "chain", "data", "data", col, L) for sd in SEEDS]
            v = [x for x in v if x is not None]
            parts.append(f"{col}({L * 0.10714:.2f}) {np.median(v):.2f} [{min(v):.2f}, {max(v):.2f}]" if v else f"{col} -")
        a = [R.at(10, sd, arm, "chain", "acf_abs", 50) for sd in SEEDS]
        a = [x for x in a if x is not None]
        parts.append(f"|d| corr(5.36) {np.median(a):.2f}" if a else "|d| -")
        print(f"  {arm:6s} " + "  ".join(parts))
    print("EM fits (iterations run, stop reason), by step:")
    for s in STEPS:
        xs = [R.get(s, sd, "nk1em", "chain") for sd in SEEDS]
        xs = [x for x in xs if x is not None]
        print(f"  s={s}: " + ", ".join(f"{int(x['em_iters'])} {x['em_stop']} (ckpt {int(x['checkpoint'])})" for x in xs))
    print("pair window fits, selected checkpoint (nk2w | nk2em), by step:")
    for s in PAIR_EM_STEPS:
        ck = {a: [R.get(s, sd, a, "chain") for sd in SEEDS] for a in PAIR_WINDOW_ARMS}
        print(f"  s={s}: " + " | ".join(" ".join(str(int(x["checkpoint"])) if x is not None else "-" for x in ck[a])
                                         for a in PAIR_WINDOW_ARMS))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=str(ROOT / "outputs" / "hpc_E134"))
    args = ap.parse_args(argv)
    path = Path(args.outputs) / "e134.csv"
    if not path.exists():
        print(f"E134: missing {path}")
        return 1
    R = Rows(pd.read_csv(path))
    G = gates(R, None)
    for k, (ok, txt) in G.items():
        print(f"{k} {'PASS' if ok else 'FAIL'}: {txt}")
    for k, (ok, txt) in predictions(R).items():
        print(f"{k} {'CONFIRMED' if ok else 'FALSIFIED'}: {txt}")
    try:
        summary(R)
    except Exception as exc:                                    # the summary is a print-out, never a verdict
        print(f"(summary skipped: {exc})")
    return 0 if all(ok for ok, _ in G.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
