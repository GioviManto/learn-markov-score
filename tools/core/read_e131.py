#!/usr/bin/env python
"""E131 — the predeclared read (experiments/registry/E131.json): gates G1-G4, predictions P1-P5, rule R1, D1-D3.

Is the diffusion sampler's N(0, I) start at T = 3 the cause of E129's calcium result? E129's calcium kernels (direct =
E96's frozen fit, diffusion = E129's EM-through-diffusion fit) sampled with: chain, t3 (E129's sampler, seed 0), exact
(the model's own law at T = 3), t6 (N(0, I) at T = 6), steps1600 (direct, seed 0).

Written on 20 Dec 2026 BEFORE any E131 output existed (the job had not started).

Inputs (frozen): outputs/hpc_E131/{e131.csv, samples/}; outputs/hpc_E129/{e129.csv, samples/} (gates G2, G4 and the
test windows' C(r)); outputs/E131_inputs/e129_calcium_fits.csv (G4).

Conventions fixed here, before the data:
  * ratio(run, q) = q of the run / q of the chain of the same (dataset, seed, fit), q in {var, between}; per dataset the
    median over seeds 0-3 (steps1600 and t3: seed 0 only).
  * kappa(dataset) = 1 + exp(-6) * 512 * (seed median of the direct chain's between-sequence variance).
  * C(r) is a row's 'acf' column (r = 0..64); dist = mean over r = 1..64 of |C_run(r) - C_test(r)| with C_test the
    'ref' row of E129 for the same (dataset, seed); per dataset the mean over seeds of the per-seed dist (E129's D1).
    A = direct chain; D = diffusion-fit kernel with the named sampler.
  * A missing or FAILED run counts AGAINST every prediction it enters (for 'D not closer' predictions it counts as D
    closer). R1 is evaluated on present runs only.
  * Exit status 1 if a gate fails or an input is missing; predictions print verdicts and do not set the exit status.

    PYTHONPATH=src python tools/core/read_e131.py
"""
from __future__ import annotations

import csv
import sys

import numpy as np
import pandas as pd
from _jgb_review import ROOT, verdict

DATASETS = tuple(range(1, 11))
SEEDS = (0, 1, 2, 3)
FITS = ("direct", "diffusion")
KAPPA_SETS = (3, 5, 6, 8)
OUT = ROOT / "outputs" / "hpc_E131"
E129 = ROOT / "outputs" / "hpc_E129"
INPUTS = ROOT / "outputs" / "E131_inputs" / "e129_calcium_fits.csv"
LAGS = np.arange(1, 65)


def load():
    for p in (OUT / "e131.csv", E129 / "e129.csv", INPUTS):
        if not p.exists():
            print(f"missing input: {p}")
            sys.exit(1)
    d = pd.read_csv(OUT / "e131.csv")
    old = pd.read_csv(E129 / "e129.csv", low_memory=False)
    return d, old


def acf(s) -> np.ndarray:
    return np.array([float(x) for x in str(s).split(";")]) if isinstance(s, str) else np.full(65, np.nan)


def get(d, k, s, fit, smp):
    ok = d[d.failed == 0] if "failed" in d else d
    r = ok[(ok.k == k) & (ok.seed == s) & (ok.fit == fit) & (ok.sampler == smp)]
    return r.iloc[0] if len(r) == 1 else None


def ratio(d, k, fit, smp, q, seeds=SEEDS) -> float:
    v = []
    for s in seeds:
        a, c = get(d, k, s, fit, smp), get(d, k, s, fit, "chain")
        if a is None or c is None:
            return np.nan
        v.append(float(a[q]) / float(c[q]))
    return float(np.median(v))


def test_ref(old) -> dict:
    r = old[(old.family == "calcium") & (old.kind == "ref")]
    return {(int(a.k), int(a.seed)): acf(a.acf) for _, a in r.iterrows()}


def dist(d, ref, k, fit, smp) -> float:
    v = []
    for s in SEEDS:
        r = get(d, k, s, fit, smp)
        c = ref.get((k, s))
        x = acf(r.acf) if r is not None else None
        if x is None or c is None or len(x) <= LAGS[-1] or len(c) <= LAGS[-1]:
            return np.nan
        v.append(float(np.mean(np.abs(x[LAGS] - c[LAGS]))))
    return float(np.mean(v))


# ============================================================================================ gates

def gate_g1(d):
    c = d[d.sampler == "chain"]
    need = len(DATASETS) * len(SEEDS) * len(FITS)
    rel = np.abs(c.test_dsm / c.frozen_dsm - 1.0) if len(c) else pd.Series([np.inf])
    ok = len(c) == need and bool((rel <= 1e-6).all())
    return ok, f"{len(c)}/{need} kernels, max rel {float(rel.max()):.1e}"


def gate_g2(d):
    worst, n, missing = 0.0, 0, 0
    for k in DATASETS:
        for fit in FITS:
            for s in SEEDS:
                ref = E129 / "samples" / f"calcium_k{k}_s{s}_{fit}.npz"
                pairs = [("chain", "chain")] + ([("t3", "diffusion")] if s == 0 else [])
                for smp, key in pairs:
                    p = OUT / "samples" / f"calcium_k{k}_s{s}_{fit}_{smp}.npy"
                    if not p.exists() or not ref.exists():
                        missing += 1
                        continue
                    a, b = np.load(p), np.load(ref)[key]
                    worst = max(worst, float(np.abs(a - b).max()) if a.shape == b.shape else np.inf)
                    n += 1
    return missing == 0 and worst < 1e-4, f"{n} sample sets compared, {missing} missing, max |diff| {worst:.1e}"


def gate_g3(d):
    need = ([(k, s, f, smp) for smp in ("chain", "exact", "t6") for f in FITS for k in DATASETS for s in SEEDS]
            + [(k, 0, f, "t3") for f in FITS for k in DATASETS] + [(k, 0, "direct", "steps1600") for k in DATASETS])
    bad = [x for x in need if (r := get(d, *x)) is None or int(r.n_seq) != 64 or int(r.seq_len) != 512]
    failed = int((d.failed != 0).sum()) if "failed" in d else 0
    return not bad and failed == 0, f"{len(need) - len(bad)}/{len(need)} runs, {failed} failed"


def gate_g4(old):
    csv.field_size_limit(sys.maxsize)
    with INPUTS.open(newline="") as fh:
        a = list(csv.DictReader(fh))
    with (E129 / "e129.csv").open(newline="") as fh:
        b = [r for r in csv.DictReader(fh) if r["family"] == "calcium" and r["kind"] == "fit"]
    return a == b, f"{len(a)} copied rows, {len(b)} frozen rows, equal={a == b}"


# ============================================================================================ predictions

def _interval(d, fit, smp, seeds, lo_b, hi_b, lo_v, hi_v):
    rb = {k: ratio(d, k, fit, smp, "between", seeds) for k in DATASETS}
    rv = {k: ratio(d, k, fit, smp, "var", seeds) for k in DATASETS}
    nb = sum(1 for k in DATASETS if np.isfinite(rb[k]) and lo_b <= rb[k] <= hi_b)
    nv = sum(1 for k in DATASETS if np.isfinite(rv[k]) and lo_v <= rv[k] <= hi_v)
    return nb, nv, rb, rv


def p1(d):
    nb, nv, rb, rv = _interval(d, "direct", "exact", SEEDS, 0.8, 1.25, 0.9, 1.1)
    return verdict("P1 direct, exact start: between ratio in [0.8, 1.25] and var ratio in [0.9, 1.1] in >= 9/10",
                   nb >= 9 and nv >= 9, f"between {nb}/10, var {nv}/10")


def p2(d):
    nb, nv, rb, rv = _interval(d, "direct", "t6", SEEDS, 0.8, 1.25, 0.9, 1.1)
    return verdict("P2 direct, T = 6: the same intervals in >= 8/10", nb >= 8 and nv >= 8,
                   f"between {nb}/10, var {nv}/10")


def p3(d):
    v = {k: ratio(d, k, "direct", "steps1600", "between", (0,)) for k in KAPPA_SETS}
    n = sum(1 for k in KAPPA_SETS if np.isfinite(v[k]) and v[k] < 0.5)
    return verdict("P3 direct, 1600 steps (seed 0): between ratio < 0.5 in >= 3 of datasets 3, 5, 6, 8", n >= 3,
                   ", ".join(f"k{k} {v[k]:.2f}" for k in KAPPA_SETS))


def closer(d, ref, smp, missing_counts_as_closer=True) -> tuple[int, dict]:
    n, per = 0, {}
    for k in DATASETS:
        a, b = dist(d, ref, k, "direct", "chain"), dist(d, ref, k, "diffusion", smp)
        per[k] = (a, b)
        if np.isfinite(a) and np.isfinite(b):
            n += int(b < a)
        else:
            n += int(missing_counts_as_closer)
    return n, per


def p45(d, ref, smp, name):
    n, per = closer(d, ref, smp)
    verdict(f"{name} D ({smp}) closer than A to the test C(r) in at most 7 of 10 datasets", n <= 7,
            f"D closer in {n}/10; " + " ".join(f"k{k} {a:.3f}/{b:.3f}" for k, (a, b) in per.items()))
    return n


def r1(d, ref):
    a, pa = closer(d, ref, "exact", missing_counts_as_closer=False)
    b, pb = closer(d, ref, "t6", missing_counts_as_closer=False)
    present = min(sum(all(np.isfinite(v)) for v in pa.values()), sum(all(np.isfinite(v)) for v in pb.values()))
    if a >= 8 and b >= 8:
        tail = "STANDS"
    elif present < 10:
        tail = f"is not decided: only {present}/10 datasets present"
    else:
        tail = "is recorded as a sampler artefact"
    print(f"R1: D closer than A with exact {a}/10 and t6 {b}/10 ({present} datasets present) -> "
          f"E129's calcium 'found' {tail}")


# ============================================================================================ descriptive

def d1(d):
    print("\nD1 ratios to the chain (seed medians), and kappa:")
    print("   k  kappa | between: t3(s0) exact  t6  1600(s0) | var: t3(s0) exact  t6  1600(s0) | fit")
    for fit in FITS:
        for k in DATASETS:
            b = [get(d, k, s, "direct", "chain") for s in SEEDS]
            kap = 1 + np.exp(-6.0) * 512 * np.median([float(x["between"]) for x in b]) if all(x is not None for x in b) else np.nan
            cols = []
            for q in ("between", "var"):
                cols.append(" ".join(f"{ratio(d, k, fit, smp, q, seeds):5.2f}" for smp, seeds in
                                     (("t3", (0,)), ("exact", SEEDS), ("t6", SEEDS), ("steps1600", (0,)))))
            print(f"   {k:2d} {kap:5.2f} | {cols[0]} | {cols[1]} | {fit}")


def d2(d, ref):
    show = (1, 2, 4, 8, 16, 32, 64)
    print("\nD2 C(r), medians over datasets of seed medians, r = " + ", ".join(map(str, show)) + ":")
    t = np.nanmedian([np.nanmedian([ref[(k, s)][list(show)] for s in SEEDS if (k, s) in ref], axis=0)
                      for k in DATASETS], axis=0)
    print("   test windows        " + " ".join(f"{x:+.3f}" for x in t))
    for fit in FITS:
        for smp in ("chain", "t3", "exact", "t6", "steps1600"):
            per = []
            for k in DATASETS:
                v = [acf(r.acf)[list(show)] for s in SEEDS
                 if (r := get(d, k, s, fit, smp)) is not None and len(acf(r.acf)) > max(show)]
                if v:
                    per.append(np.median(v, axis=0))
            if per:
                print(f"   {fit:9s} {smp:9s} " + " ".join(f"{x:+.3f}" for x in np.median(per, axis=0)))


def d3(d):
    print("\nD3 wall time per run (median, minutes):")
    for smp in ("chain", "t3", "exact", "t6", "steps1600"):
        r = d[d.sampler == smp]
        if len(r):
            print(f"   {smp:9s} {r.wall.median() / 60:7.1f}  (n = {len(r)})")


def main() -> int:
    d, old = load()
    ref = test_ref(old)
    checks = [("G1 rebuilt kernels' test DSM = frozen", gate_g1(d)), ("G2 reruns = E129's samples", gate_g2(d)),
              ("G3 coverage", gate_g3(d)), ("G4 inputs = E129's frozen fit rows", gate_g4(old))]
    for name, (ok, msg) in checks:
        print(f"{name}: {msg} -> {'PASS' if ok else 'FAIL'}")
    p1(d)
    p2(d)
    p3(d)
    p45(d, ref, "exact", "P4")
    p45(d, ref, "t6", "P5")
    r1(d, ref)
    d1(d)
    d2(d, ref)
    d3(d)
    ok = all(c[1][0] for c in checks)
    print(f"\n(gates {'passed' if ok else 'FAILED: verdicts are provisional'})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
