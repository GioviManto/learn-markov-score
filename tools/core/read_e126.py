#!/usr/bin/env python
"""E126 — the predeclared read (experiments/registry/E126.json): gates G1-G3, predictions P1-P3, D1-D2.

Inputs (frozen): outputs/hpc_E126/{e126.csv, samples/}; for the gates, E110's and E119's frozen samples of seed 0
(outputs/hpc_E110_*/samples, hpc_E119_*/samples) and their gen rows at L = 512.

The correlation at distance r is figs_v6_gen.acf (pooled over sequences) on all of a seed's sequences; the data band is
figs_v6_gen.data_band (2,000 resamples, seed 0) on Figure 17's held-out stretches (the first 16 reference stretches of
seed 0, which equal E110's reference_L512). Exit status 1 if a gate fails or an input is missing, else 0.

    PYTHONPATH=src python tools/core/read_e126.py [--outputs DIR]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "paper_figs"))

L = 512
LAGS = np.array([1, 2, 4, 8, 16, 32, 64])
BIG = {"laplace": 2048, "field": 2048, "hairpin": 256, "calcium": 512, "alanine": 4096}
K = {"calcium": 7}
SEEDS = {"laplace": range(8), "field": range(8), "hairpin": range(8), "calcium": range(4), "alanine": range(4)}
M = {"alanine": 16}                                              # sequences per seed; 64 on 1-D data
ARMS = {ds: (("kernel", "kernel_chain", "tfm_slide") if ds == "alanine" else
             ("kernel", "kernel_chain", "window", "tfm_slide", "mlp_slide")) for ds in BIG}
SRC = {"kernel": ("E110", "kernel_L512"), "kernel_chain": ("E110", "kernel_chain_L512"), "window": ("E110", "window_L512"),
       "tfm_slide": ("E119", "tfm_slide_L512"), "mlp_slide": ("E119", "mlp_slide_L512"),
       "reference": ("E110", "reference_L512")}
TOL = {"kernel": 1e-8, "kernel_chain": 1e-8, "reference": 1e-8, "window": 1e-4, "tfm_slide": 1e-4, "mlp_slide": 1e-4}


def name(ds: str, s: int) -> str:
    return f"{ds}_k{K.get(ds, 0)}_s{s}_n{BIG[ds]}.npz"


def frozen_sample(out: Path, exp: str, ds: str) -> dict:
    fs = sorted(out.glob(f"hpc_{exp}_*/samples/{name(ds, 0)}"))
    if len(fs) != 1:
        raise FileNotFoundError(f"{exp} seed-0 samples for {ds}: {fs}")
    return dict(np.load(fs[0]))


def gate_g1(out: Path, new: Path) -> tuple[bool, list]:
    ok, msgs = True, []
    for ds in BIG:
        z = dict(np.load(new / "samples" / name(ds, 0)))
        src = {e: frozen_sample(out, e, ds) for e in ("E110", "E119")}
        for arm in ARMS[ds] + ("reference",):
            exp, key = SRC[arm]
            ref = src[exp][key]
            got = z[arm][: len(ref)]
            d = float(np.abs(got - ref).max()) if got.shape == ref.shape else np.inf
            ok &= d <= TOL[arm]
            msgs.append(f"{ds}/{arm} {d:.1e}{'' if d <= TOL[arm] else ' FAIL'}")
    return ok, msgs


def gate_g2(out: Path, rows: pd.DataFrame) -> tuple[bool, str]:
    f = [pd.read_csv(p) for p in sorted(out.glob("hpc_E110_*/e110.csv")) + sorted(out.glob("hpc_E119_*/e119.csv"))]
    ref = pd.concat(f, ignore_index=True)
    ref = ref[(ref.kind == "gen") & (ref.L == L)]
    ref = ref[ref.apply(lambda r: r.n == BIG.get(r.dataset, -1), axis=1)]
    ref = ref.drop_duplicates(["dataset", "k", "seed", "arm"], keep="last").set_index(["dataset", "k", "seed", "arm"])
    g = rows[rows.kind == "gen"]
    worst, n, missing = 0.0, 0, []
    for _, r in g[g.arm != "heldout"].iterrows():
        key = (r.dataset, int(r.k), int(r.seed), r.arm)
        if key not in ref.index:
            missing.append(key)
            continue
        for c in ("acf1_gen", "var_gen"):
            worst = max(worst, abs(r[c] - ref.loc[key, c]) / abs(ref.loc[key, c]))
        n += 1
    ok = not missing and worst <= 1e-6 and n == sum(len(SEEDS[d]) * len(ARMS[d]) for d in BIG)
    return ok, f"{n} (dataset, seed, arm) rows compared, worst relative difference {worst:.1e}" + (
        f"; no frozen row for {missing[:3]}" if missing else "")


def gate_g3(new: Path) -> tuple[bool, str]:
    bad = []
    for ds in BIG:
        for s in SEEDS[ds]:
            f = new / "samples" / name(ds, s)
            if not f.is_file():
                bad.append(f.name)
                continue
            z = np.load(f)
            for arm in ARMS[ds]:
                if arm not in z.files or z[arm].shape[:2] != (M.get(ds, 64), L):
                    bad.append(f"{f.name}:{arm}")
    n = sum(len(SEEDS[d]) for d in BIG)
    return not bad, f"{n - len({b.split(':')[0] for b in bad})}/{n} cells complete" + (f"; bad {bad[:4]}" if bad else "")


def curves(new: Path, ds: str) -> dict:
    """arm -> array (seeds, lags) of the correlation at distance r, each seed on all of its sequences."""
    import figs_v6_gen as fg
    out = {}
    for arm in ARMS[ds]:
        out[arm] = np.array([fg.acf(np.load(new / "samples" / name(ds, s))[arm], LAGS) for s in SEEDS[ds]])
    return out


def data_band(out: Path, ds: str):
    import figs_v6_gen as fg
    R = np.asarray(frozen_sample(out, "E110", ds)["reference_L512"], float)
    return fg.acf(R, LAGS), *fg.data_band(R, LAGS)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    args = ap.parse_args(argv)
    out = Path(args.outputs)
    new = out / "hpc_E126"
    try:
        rows = pd.read_csv(new / "e126.csv")
        g3, m3 = gate_g3(new)
        g1, m1 = gate_g1(out, new) if g3 else (False, ["skipped: cells missing"])
        g2, m2 = gate_g2(out, rows)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"E126 inputs missing or incomplete: {exc}")
        return 1
    print(f"G1 seed 0 reproduces the frozen samples (max abs difference): {'; '.join(m1)} -> {'PASS' if g1 else 'FAIL'}")
    print(f"G2 every seed reproduces E110/E119's acf1_gen and var_gen: {m2} -> {'PASS' if g2 else 'FAIL'}")
    print(f"G3 coverage: {m3} -> {'PASS' if g3 else 'FAIL'}")
    if not g3:
        return 1

    C = {ds: curves(new, ds) for ds in BIG}
    band = {ds: data_band(out, ds) for ds in BIG}
    p1 = {}
    for ds in ("laplace", "field"):
        med = np.median(C[ds]["kernel"], axis=0)
        q10, q90 = np.quantile(C[ds]["kernel"], [0.1, 0.9], axis=0)
        _, lo, hi = band[ds]
        p1[ds] = (int(np.sum((med >= lo) & (med <= hi))), int(np.sum((q90 >= lo) & (q10 <= hi))))
    ok1 = all(v == (7, 7) for v in p1.values())
    print(f"P1 kernel seed median inside the data band / seed band overlapping it, of 7 distances: {p1} -> "
          f"{'CONFIRMED' if ok1 else 'FALSIFIED'}")
    i8 = int(np.flatnonzero(LAGS == 8)[0])
    below_band = {ds: bool(np.median(C[ds]["window"], axis=0)[i8] < band[ds][1][i8]) for ds in ("laplace", "field")}
    below_kernel = {ds: bool(np.median(C[ds]["window"], axis=0)[i8] < np.median(C[ds]["kernel"], axis=0)[i8])
                    for ds in ("laplace", "field", "hairpin", "calcium")}
    ok2 = all(below_band.values()) and all(below_kernel.values())
    print(f"P2 window CNN at r = 8: below the data band {below_band}; below the kernel {below_kernel} -> "
          f"{'CONFIRMED' if ok2 else 'FALSIFIED'}")
    p3 = {}
    for r in (8, 16, 32):
        i = int(np.flatnonzero(LAGS == r)[0])
        h = C["hairpin"]
        p3[r] = int(np.sum((h["kernel"][:, i] > h["tfm_slide"][:, i]) & (h["kernel"][:, i] > h["window"][:, i])))
    ok3 = all(v >= 6 for v in p3.values())
    print(f"P3 hairpin, seeds where the kernel is above the transformer and the window CNN: {p3} -> "
          f"{'CONFIRMED' if ok3 else 'FALSIFIED'}")

    print("\nD1 correlation at r = " + ", ".join(map(str, LAGS)) + ": seed median [10%, 90%]")
    for ds in BIG:
        ref, lo, hi = band[ds]
        print(f"  {ds:8s} data      " + "  ".join(f"{a:.3f} [{b:.2f},{c:.2f}]" for a, b, c in zip(ref, lo, hi)))
        for arm, c in C[ds].items():
            q = np.quantile(c, [0.1, 0.5, 0.9], axis=0)
            print(f"  {ds:8s} {arm:12s}" + "  ".join(f"{m:.3f} [{a:.2f},{b:.2f}]" for a, m, b in q.T))
    print("\nD2 variance of the generated sequences over the data's: seed median [min, max]")
    g = rows[(rows.kind == "gen") & (rows.arm != "heldout")].assign(v=lambda d: d.var_gen / d.var_ref)
    for (ds, arm), x in g.groupby(["dataset", "arm"]):
        print(f"  {ds:8s} {arm:12s} {x.v.median():.3f} [{x.v.min():.3f}, {x.v.max():.3f}]")
    return 0 if (g1 and g2 and g3) else 1


if __name__ == "__main__":
    sys.exit(main())
