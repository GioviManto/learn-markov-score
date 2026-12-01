#!/usr/bin/env python
"""Read E106 (first-order chains as latent video: synth oracle, alanine, hairpin, colloid) against
experiments/registry/E106.json.

    python tools/core/read_e106.py

Inputs: every outputs/hpc_E106_*/ directory (check.csv, oracle.csv, ref.csv, kernels.csv, nets.csv, wherever each job
wrote them). Written on 1 Dec 2026 BEFORE any E106 output existed (a --quick smoke run checked only that the driver
runs). Conventions fixed here:
  * a fit's figure is its level = -1 row at L = d (32) or L = d_long (96); n = n_req; comparisons paired by seed; a
    missing or FAILED cell is NaN and a comparison with a NaN side counts AGAINST the prediction; duplicate rows of a
    cell (a resumed job) keep the last;
  * the reference of a dataset is the oracle (synth) or lmmse (real data), at the same L;
  * "our arm" per (dataset, seed, n) for P1 is ours, or ours_noise where it runs if its VALIDATION DSM (the minimum of
    its val_curve, i.e. the selected checkpoint's) is lower;
  * G1: every dataset's check row has sha_ok = 1; G2: the grid_check of the (seed 0, n = 256) cell of every kernel arm
    of every dataset <= 1e-2 (missing fails); G3: the oracle_gate row <= 5e-3; G4: every expected cell present and
    not FAILED (sizes above a dataset's pool are not expected);
  * P1: per dataset, at each n in (16, 64, 256), our arm below each of unet, tfm_rel, tfm_abs in >= 6/8 seeds; P1 holds
    on a dataset only if all nine counts do; the verdict lists the datasets where it holds and is CONFIRMED only if it
    holds on all four;
  * P2: per seed, rel = (value_96 / ref_96) / (value_32 / ref_32) - 1; for ours and ours_noise |seed median of rel|
    <= 0.02 at every (dataset, n); for tfm_abs seed median of rel > 0.20 at every (dataset, n);
  * P3: hairpin, every n: ours_noise below ours (d = 32) in >= 6/8 seeds;
  * P4: synth, n in (256, 1024, 4096): seed median of ours / oracle (d = 32) <= 1.01.
Descriptive: D1 ratio-to-reference medians and quartiles per (dataset, n, arm, L); D2 the first n at which each network's
median comes within 1% of ours'; D3 tfm_rel's rel per (dataset, n); D4 ours_noise sigma^2, at_cap fractions, parameter
counts and wall times; D5 per-level network / ours medians at n = 64 and the largest n.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from _jgb_review import ROOT, csvs, verdict

SEEDS = tuple(range(8))
DATASETS = ("synth", "alanine", "hairpin", "colloid")
SIZES = (16, 64, 256, 1024, 4096)
NETS = ("unet", "tfm_rel", "tfm_abs")
NOISE = ("hairpin", "colloid")
D, DL = 32, 96


def load():
    pat = lambda name: f"outputs/hpc_E106_*/**/{name}"  # noqa: E731
    check = csvs(pat("check.csv"), "outputs/hpc_E106_*/check.csv")
    frames = [csvs(pat(n), f"outputs/hpc_E106_*/{n}", required=False) for n in ("oracle.csv", "ref.csv", "kernels.csv",
                                                                                 "nets.csv")]
    t = pd.concat([f for f in frames if f is not None], ignore_index=True)
    t["failed"] = t.get("failed", 0)
    t["failed"] = t["failed"].fillna(0).astype(int)
    return check.drop_duplicates("dataset", keep="last"), t


def pools(check):
    return {r.dataset: int(r.pool) for r in check.itertuples()}


def arms_of(ds):
    return ("ours", "ours_noise") if ds in NOISE else ("ours",)


def sizes_of(ds, pool):
    return [n for n in SIZES if n <= pool.get(ds, 0)]


def dsm_table(t):
    x = t[(t.metric == "dsm") & (t.failed == 0)]
    return x.drop_duplicates(["dataset", "seed", "n_req", "arm", "L", "level"], keep="last")


def val(t, ds, seed, n, arm, L=D, level=-1):
    v = t[(t.dataset == ds) & (t.seed == seed) & (t.n_req == n) & (t.arm == arm) & (t.L == L) & (t.level == level)].value
    return float(v.iloc[0]) if len(v) else float("nan")


def ref(t, ds, L=D, level=-1):
    arm = "oracle" if ds == "synth" else "lmmse"
    v = t[(t.dataset == ds) & (t.arm == arm) & (t.L == L) & (t.level == level)].value
    return float(v.iloc[0]) if len(v) else float("nan")


def val_min(t, ds, seed, n, arm):
    r = t[(t.dataset == ds) & (t.seed == seed) & (t.n_req == n) & (t.arm == arm) & (t.level == -1) & (t.L == D)]
    if not len(r) or not isinstance(r.val_curve.iloc[0], str):
        return float("nan")
    return min(float(p.split(":")[1]) for p in r.val_curve.iloc[0].split(";"))


def ours_choice(t, ds, seed, n):
    if ds not in NOISE:
        return "ours"
    a, b = val_min(t, ds, seed, n, "ours"), val_min(t, ds, seed, n, "ours_noise")
    if not np.isfinite(b):
        return "ours"
    if not np.isfinite(a):
        return "ours_noise"
    return "ours_noise" if b < a else "ours"


def below(x, y):
    return np.isfinite(x) and np.isfinite(y) and x < y


def rel_change(t, ds, seed, n, arm):
    r32 = val(t, ds, seed, n, arm, D) / ref(t, ds, D)
    r96 = val(t, ds, seed, n, arm, DL) / ref(t, ds, DL)
    return r96 / r32 - 1.0


def med(xs):
    xs = np.asarray(xs, float)
    return float(np.median(xs)) if np.all(np.isfinite(xs)) and len(xs) else float("nan")


def main():
    check, raw = load()
    t = dsm_table(raw)
    pool = pools(check)
    print("E106 read (outputs/hpc_E106_*)\n")

    # ---------------------------------------------------------------- gates
    g1 = all(int(check[check.dataset == ds].sha_ok.iloc[0]) == 1 if (check.dataset == ds).any() else False
             for ds in DATASETS)
    print("G1 data:", "PASS" if g1 else "FAIL", check[["dataset", "sha_ok", "pool", "n_test_rows", "n_test_long_rows"]]
          .to_string(index=False))
    g2_rows = []
    for ds in DATASETS:
        for arm in arms_of(ds):
            r = raw[(raw.dataset == ds) & (raw.seed == 0) & (raw.n_req == 256) & (raw.arm == arm) & (raw.level == -1)]
            gc = float(r.grid_check.iloc[0]) if len(r) and "grid_check" in r else float("nan")
            g2_rows.append((ds, arm, gc))
    g2 = all(np.isfinite(g) and g <= 1e-2 for _, _, g in g2_rows)
    print("G2 kernel grid:", "PASS" if g2 else "FAIL", "  ".join(f"{d}/{a} {g:.2e}" for d, a, g in g2_rows))
    og = raw[raw.arm == "oracle_gate"]
    g3v = float(og.value.iloc[-1]) if len(og) else float("nan")
    g3 = np.isfinite(g3v) and g3v <= 5e-3
    print(f"G3 oracle grid: {'PASS' if g3 else 'FAIL'}  {g3v:.2e}")
    missing, failed = [], int((raw.failed == 1).sum())
    for ds in DATASETS:
        for n in sizes_of(ds, pool):
            for arm in arms_of(ds) + NETS:
                for s in SEEDS:
                    for L in (D, DL):
                        if not np.isfinite(val(t, ds, s, n, arm, L)):
                            missing.append((ds, s, n, arm, L))
        for L in (D, DL):
            if not np.isfinite(ref(t, ds, L)):
                missing.append((ds, "ref", L))
    g4 = not missing
    print(f"G4 coverage: {'PASS' if g4 else 'FAIL'}  missing/failed {len(missing)} (FAILED rows {failed})"
          + (f"  first: {missing[:5]}" if missing else ""))
    gates = g1 and g2 and g3 and g4
    print("gates:", "ALL PASS" if gates else "NOT ALL PASS (verdicts below do not stand)", "\n")

    # ---------------------------------------------------------------- predictions
    p1_ok_ds, p1_detail = [], []
    for ds in DATASETS:
        ok = True
        cells = []
        for n in (16, 64, 256):
            for net in NETS:
                c = sum(below(val(t, ds, s, n, ours_choice(t, ds, s, n)), val(t, ds, s, n, net)) for s in SEEDS)
                cells.append(f"n{n}/{net} {c}/8")
                ok &= c >= 6
        if ok:
            p1_ok_ds.append(ds)
        p1_detail.append(f"{ds}: {'holds' if ok else 'fails'} ({', '.join(cells)})")
    verdict("P1 (small n, every dataset)", len(p1_ok_ds) == len(DATASETS), f"holds on {p1_ok_ds}")
    for line in p1_detail:
        print("     ", line)

    ok_ours, ok_abs, lines = True, True, []
    for ds in DATASETS:
        for n in sizes_of(ds, pool):
            parts = []
            for arm in arms_of(ds) + ("tfm_abs",):
                m = med([rel_change(t, ds, s, n, arm) for s in SEEDS])
                parts.append(f"{arm} {m:+.3f}")
                if arm == "tfm_abs":
                    ok_abs &= np.isfinite(m) and m > 0.20
                else:
                    ok_ours &= np.isfinite(m) and abs(m) <= 0.02
            lines.append(f"{ds} n{n}: " + ", ".join(parts))
    verdict("P2 (length: ours flat within 2%, tfm_abs up > 20%)", ok_ours and ok_abs,
            f"ours part {'holds' if ok_ours else 'fails'}, tfm_abs part {'holds' if ok_abs else 'fails'}")
    for line in lines:
        print("     ", line)

    p3, cells = True, []
    for n in sizes_of("hairpin", pool):
        c = sum(below(val(t, "hairpin", s, n, "ours_noise"), val(t, "hairpin", s, n, "ours")) for s in SEEDS)
        cells.append(f"n{n} {c}/8")
        p3 &= c >= 6
    verdict("P3 (hairpin: ours_noise below ours)", p3, ", ".join(cells))

    p4, cells = True, []
    for n in (256, 1024, 4096):
        m = med([val(t, "synth", s, n, "ours") / ref(t, "synth") for s in SEEDS])
        cells.append(f"n{n} {m:.4f}")
        p4 &= np.isfinite(m) and m <= 1.01
    verdict("P4 (synth: ours within 1% of the oracle at n >= 256)", p4, ", ".join(cells))

    # ---------------------------------------------------------------- descriptive
    print("\nD1 ratio to reference (seed median [q25, q75])")
    for ds in DATASETS:
        print(f"  {ds}  ref d32 {ref(t, ds, D):.4f}  d96 {ref(t, ds, DL):.4f}  (lmmse d32 "
              f"{float(t[(t.dataset == ds) & (t.arm == 'lmmse') & (t.L == D) & (t.level == -1)].value.iloc[0]) if ((t.dataset == ds) & (t.arm == 'lmmse')).any() else float('nan'):.4f})")
        for L in (D, DL):
            for arm in arms_of(ds) + NETS:
                vals = []
                for n in sizes_of(ds, pool):
                    r = np.array([val(t, ds, s, n, arm, L) / ref(t, ds, L) for s in SEEDS])
                    r = r[np.isfinite(r)]
                    vals.append(f"n{n} {np.median(r):.3f} [{np.quantile(r, .25):.3f},{np.quantile(r, .75):.3f}]"
                                if len(r) else f"n{n} -")
                print(f"    L{L} {arm:10s} " + "  ".join(vals))
    print("\nD2 first n where a network's median is within 1% of ours'")
    for ds in DATASETS:
        out = []
        for net in NETS:
            first = next((n for n in sizes_of(ds, pool)
                          if med([val(t, ds, s, n, net) for s in SEEDS]) <= 1.01 * med([val(t, ds, s, n, ours_choice(t, ds, s, n)) for s in SEEDS])), None)
            out.append(f"{net} {first}")
        print(f"  {ds}: " + ", ".join(out))
    print("\nD3 tfm_rel length change (seed median of rel)")
    for ds in DATASETS:
        print(f"  {ds}: " + ", ".join(f"n{n} {med([rel_change(t, ds, s, n, 'tfm_rel') for s in SEEDS]):+.3f}"
                                       for n in sizes_of(ds, pool)))
    print("\nD4 sigma^2 (ours_noise), at_cap, params, wall")
    lv = raw[(raw.level == -1) & (raw.L == D) & (raw.metric == "dsm")]
    for ds in NOISE:
        s2 = lv[(lv.dataset == ds) & (lv.arm == "ours_noise")].groupby("n_req").sigma2.median()
        print(f"  {ds} sigma2 by n: " + ", ".join(f"{int(k)}: {v:.4f}" for k, v in s2.items()))
    for arm in ("ours", "ours_noise") + NETS:
        a = lv[lv.arm == arm]
        if len(a):
            print(f"  {arm:10s} at_cap {a.at_cap.mean():.2f}  params {int(a.n_params.median())}  wall median "
                  f"{a.wall.median() / 60:.1f} min")
    print("\nD5 per-level network / ours (seed medians) at n = 64 and the largest n")
    levels = sorted(x for x in t.level.unique() if x >= 0)
    for ds in DATASETS:
        for n in sorted({64, max(sizes_of(ds, pool) or [64])}):
            for net in NETS:
                row = [med([val(t, ds, s, n, net, D, lv_) / val(t, ds, s, n, ours_choice(t, ds, s, n), D, lv_)
                            for s in SEEDS]) for lv_ in levels]
                print(f"  {ds} n{n} {net:8s} " + " ".join(f"{x:.2f}" for x in row))


if __name__ == "__main__":
    main()
