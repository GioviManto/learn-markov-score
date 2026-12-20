#!/usr/bin/env python
"""E100 — the predeclared read (experiments/registry/E100.json, registration of 27 Nov and amendment of 16 Dec 2026):
gates G1-G5, predictions P1-P3 and P5-P9 (P4 deferred by the amendment), D1-D3.

The kernel's BP score plus a small learned correction (hybrid_window, hybrid_bigru) against the kernel alone (base), on
fGn (H = 0.6, 0.7, 0.8; n = 512, 2048), the DNA hairpin (n = 16, 256) and real calcium (datasets 1-10; n = 16, 512).

Written on 20 Dec 2026 BEFORE any E100 row was opened. The outputs had been fetched and frozen at 09:38 UTC that
morning, before this reader existed (a slip against the plan); nothing of them had been seen except the last three
lines of the job log (three calcium hybrid_window rows).

Inputs (frozen): outputs/hpc_E100/e100.csv; E96's outputs/hpc_E96_{kern_a,kern_b,nets} through read_e96.table (P2, P3,
D1, D2); E83's outputs/hpc_E83_h2, h3 /arms.csv (window CNN, P6); outputs/E100_inputs and outputs/E109_inputs (G2).

Conventions fixed here, before the data:
  * A row's test metric is its 'test' column: E83's pooled relative risk (fGn), E98's or E96's test DSM (hairpin,
    calcium). Lower is better.
  * 'hybrid-first' in P1-P3 of the registration is hybrid_bigru, the hybrid the amendment names in P6, P7 and P9;
    hybrid_window's count is printed beside it, without a verdict.
  * The amendment reads P1-P3 'at the sizes run' (16 and 512): P1 and P2 at n = 512 as registered; P3, registered at
    n = 32, is read at n = 16, the small size that was run.
  * P4 (E99's synthetic rungs) was deferred by the amendment and P5 needs a hybrid-pair arm the amendment did not run:
    both are reported as NOT RUN.
  * Calcium: seed means over seeds 0-3, compared per dataset; fGn and hairpin: per seed (0-7). A missing cell makes the
    seed mean NaN, and a comparison with a NaN side counts AGAINST the prediction.
  * C(r) of generated sequences is the 'gen_acf' column; fGn's reference is the exact
    C(r) = (|r+1|^2H - 2 r^2H + |r-1|^2H) / 2.
  * D3 (size of the correction in eps units) needs a quantity the driver does not record: reported as not recorded.
  * Exit status 1 if a gate fails or an input is missing; predictions print verdicts and do not set the exit status.

    PYTHONPATH=src python tools/core/read_e100.py
"""
from __future__ import annotations

import hashlib
import json
import sys

import numpy as np
import pandas as pd
import read_e96 as r96
from _jgb_review import ROOT, verdict

FGN_H = (0.6, 0.7, 0.8)
FGN_N = (512, 2048)
HP_N = (16, 256)
CAL_N = (16, 512)
DATASETS = tuple(range(1, 11))
SEEDS8 = tuple(range(8))
SEEDS4 = (0, 1, 2, 3)
ARMS = ("base", "hybrid_window", "hybrid_bigru")
HYBRIDS = ("hybrid_window", "hybrid_bigru")
E96_NETS = ("mlp", "window", "transformer", "bigru")


def exact_acf(H: float, rmax: int) -> np.ndarray:
    r = np.arange(rmax + 1, dtype=float)
    c = 0.5 * (np.abs(r + 1) ** (2 * H) - 2 * r ** (2 * H) + np.abs(r - 1) ** (2 * H))
    c[0] = 1.0
    return c


def parse_acf(s) -> np.ndarray:
    return np.array([float(x) for x in str(s).split(";")]) if isinstance(s, str) and s else np.full(1, np.nan)


def load() -> pd.DataFrame:
    p = ROOT / "outputs" / "hpc_E100" / "e100.csv"
    if not p.exists():
        raise SystemExit(f"missing {p}")
    d = pd.read_csv(p)
    d["key"] = d["key"].astype(float).round(4)
    return d.drop_duplicates(["family", "key", "seed", "n", "arm"], keep="last").set_index(
        ["family", "key", "seed", "n", "arm"]).sort_index()


def val(d, fam, key, seed, n, arm, col="test") -> float:
    k = (fam, round(float(key), 4), int(seed), int(n), arm)
    return float(d.loc[k, col]) if k in d.index and pd.notna(d.loc[k, col]) else np.nan


def seed_mean(d, fam, key, n, arm, seeds=SEEDS4) -> float:
    v = [val(d, fam, key, s, n, arm) for s in seeds]
    return float(np.mean(v)) if np.all(np.isfinite(v)) else np.nan


def lt(a, b) -> bool:
    return bool(np.isfinite(a) and np.isfinite(b) and a < b)


def expected_cells():
    for arm in ARMS:
        for n in FGN_N:
            for H in FGN_H:
                for s in SEEDS8:
                    yield ("fgn", H, s, n, arm)
        for n in HP_N:
            for s in SEEDS8:
                yield ("hairpin", 0.0, s, n, arm)
        for n in CAL_N:
            for k in DATASETS:
                for s in SEEDS4:
                    yield ("calcium", float(k), s, n, arm)


# ============================================================================================ gates

def rel(a, b) -> float:
    return abs(a - b) / abs(b) if np.isfinite(a) and np.isfinite(b) and b != 0 else np.inf


def gate_g1_g5(d) -> tuple[bool, str]:
    """Every hybrid's checkpoint 0 equals its base on the test metric within 1e-6 relative (G1 and G5)."""
    worst, bad, n = 0.0, 0, 0
    for (fam, key, s, nn, arm) in expected_cells():
        if arm == "base":
            continue
        r = rel(val(d, fam, key, s, nn, arm, "test_ckpt0"), val(d, fam, key, s, nn, "base"))
        n += 1
        bad += int(not r <= 1e-6)
        worst = max(worst, r)
    return bad == 0, f"{n} hybrid cells, {bad} outside 1e-6, worst relative difference {worst:.1e}"


def sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def gate_g2(d) -> tuple[bool, str]:
    """The base kernels are the frozen fits: input files unchanged (hashes) and fGn bundles equal to the frozen ones."""
    msgs, ok = [], True
    man = json.loads((ROOT / "outputs" / "E100_inputs" / "manifest.json").read_text())
    for name, entry in man.items():
        p = ROOT / "outputs" / (name.split(":", 1)[1] if name.startswith("source:") else f"E100_inputs/{name}")
        same = p.exists() and sha(p) == entry["sha256"]
        ok &= same
        msgs.append(f"{p.relative_to(ROOT / 'outputs')} {'ok' if same else 'CHANGED'}")
    src = json.loads((ROOT / "outputs" / "E109_inputs" / "sources.json").read_text())
    for name, h in src.items():
        p = ROOT / name
        same = p.exists() and sha(p) == h
        ok &= same
        msgs.append(f"{name.split('/')[-2]} {'ok' if same else 'CHANGED'}")
    f = d.reset_index()
    f = f[f.family == "fgn"]
    nb = int(((f.val_bundle == f.frozen_val_bundle) & (f.test_bundle == f.frozen_test_bundle)).sum())
    ok &= nb == len(f) and len(f) > 0
    msgs.append(f"fGn bundles equal to E83's in {nb}/{len(f)} rows")
    return ok, "; ".join(msgs)


def gate_g3(d) -> tuple[bool, str]:
    exp = list(expected_cells())
    miss = [c for c in exp if (c[0], round(c[1], 4), c[2], c[3], c[4]) not in d.index
            or not np.isfinite(val(d, *c))]
    return not miss, f"{len(exp) - len(miss)}/{len(exp)} cells present {miss[:5]}"


def gate_g4(d) -> tuple[bool, str]:
    worst, bad, n = 0.0, 0, 0
    for (fam, key, s, nn, arm) in expected_cells():
        if arm != "base":
            continue
        r = rel(val(d, fam, key, s, nn, "base"), val(d, fam, key, s, nn, "base", "frozen_metric"))
        n += 1
        bad += int(not r <= 1e-6)
        worst = max(worst, r)
    return bad == 0, f"{n} base cells, {bad} outside 1e-6, worst relative difference {worst:.1e}"


# ============================================================================================ predictions

def e96_table():
    k, n, _ = r96.load()
    return r96.table(k, n)


def p1_p9(d) -> None:
    for name, arm_v in (("P1 (registration)", "hybrid_bigru"), ("P9 (amendment)", "hybrid_bigru")):
        cnt = {h: sum(lt(seed_mean(d, "calcium", k, 512, h), seed_mean(d, "calcium", k, 512, "base")) for k in DATASETS)
               for h in HYBRIDS}
        verdict(f"{name} calcium n = 512: {arm_v} below its base kernel", cnt[arm_v] >= 9,
                f"in {cnt[arm_v]}/10 datasets (need >= 9); hybrid_window {cnt['hybrid_window']}/10")


def p2(d, t96) -> None:
    cnt = {h: sum(lt(seed_mean(d, "calcium", k, 512, h), r96.seed_mean(t96, k, 512, "bigru")) for k in DATASETS)
           for h in HYBRIDS}
    verdict("P2 calcium n = 512: hybrid_bigru below E96's BiGRU", cnt["hybrid_bigru"] >= 6,
            f"in {cnt['hybrid_bigru']}/10 datasets (need >= 6); hybrid_window {cnt['hybrid_window']}/10")


def p3(d, t96) -> None:
    cnt = {}
    for h in HYBRIDS:
        cnt[h] = sum(all(lt(seed_mean(d, "calcium", k, 16, h), r96.seed_mean(t96, k, 16, net)) for net in E96_NETS)
                     for k in DATASETS)
    verdict("P3 calcium n = 16 (registered at 32): hybrid_bigru below every E96 network", cnt["hybrid_bigru"] >= 6,
            f"in {cnt['hybrid_bigru']}/10 datasets (need >= 6); hybrid_window {cnt['hybrid_window']}/10")


def e83_window() -> dict:
    out = {}
    for f in ("hpc_E83_h2", "hpc_E83_h3"):
        a = pd.read_csv(ROOT / "outputs" / f / "arms.csv")
        a = a[(a.arm == "window") & (a.n_chains == 2048) & (a.failed.fillna(0) == 0)]
        for r in a.drop_duplicates(["hurst", "seed"]).itertuples():
            out[(round(float(r.hurst), 4), int(r.seed))] = float(r.risk_pooled)
    return out


def p6(d) -> None:
    win = e83_window()
    res, ok = {}, True
    for H in (0.7, 0.8):
        vb = sum(lt(val(d, "fgn", H, s, 2048, "hybrid_bigru"), val(d, "fgn", H, s, 2048, "base")) for s in SEEDS8)
        vw = sum(lt(val(d, "fgn", H, s, 2048, "hybrid_bigru"), win.get((H, s), np.nan)) for s in SEEDS8)
        res[H] = (vb, vw)
        ok &= vb >= 7 and vw >= 6
    verdict("P6 fGn n = 2048: hybrid_bigru below its base (>= 7/8) and below E83's window CNN (>= 6/8)", ok,
            ", ".join(f"H = {H}: base {a}/8, window {b}/8" for H, (a, b) in res.items()))


def c_at(d, fam, key, s, n, arm, r) -> float:
    c = parse_acf(val_str(d, fam, key, s, n, arm, "gen_acf"))
    return float(c[r]) if len(c) > r else np.nan


def val_str(d, fam, key, s, n, arm, col):
    k = (fam, round(float(key), 4), int(s), int(n), arm)
    return d.loc[k, col] if k in d.index else None


def p7(d) -> None:
    res, ok = {}, True
    for H in (0.7, 0.8):
        ex = exact_acf(H, 8)[8]
        v = sum(lt(abs(c_at(d, "fgn", H, s, 2048, "hybrid_bigru", 8) - ex), abs(c_at(d, "fgn", H, s, 2048, "base", 8) - ex))
                for s in SEEDS8)
        res[H] = v
        ok &= v >= 7
    verdict("P7 fGn generation n = 2048: hybrid_bigru's |C(8) - C_exact(8)| below its base's", ok,
            ", ".join(f"H = {H}: {v}/8 (need >= 7)" for H, v in res.items()))


def p8(d) -> None:
    dsm_ok, parts = True, []
    for h in HYBRIDS:
        v = sum(lt(val(d, "hairpin", 0, s, 256, h), 0.99 * val(d, "hairpin", 0, s, 256, "base")) for s in SEEDS8)
        miss = sum(not np.isfinite(val(d, "hairpin", 0, s, 256, h)) for s in SEEDS8)
        dsm_ok &= (v + miss) <= 4
        parts.append(f"{h} more than 1% below base in {v}/8 seeds")
    dwell_ok = True
    med = {}
    for arm in ARMS:
        for st in ("low", "high"):
            v = [val(d, "hairpin", 0, s, 256, arm, f"q30_{st}_mean") for s in SEEDS8]
            med[(arm, st)] = float(np.median(v)) if np.all(np.isfinite(v)) else np.nan
    for h in HYBRIDS:
        for st in ("low", "high"):
            r = med[(h, st)] / med[("base", st)]
            dwell_ok &= bool(np.isfinite(r) and abs(r - 1) <= 0.10)
    parts.append("mean dwells (seed medians, folded/unfolded): " + ", ".join(
        f"{a} {med[(a, 'low')]:.1f}/{med[(a, 'high')]:.1f}" for a in ARMS))
    verdict("P8 hairpin n = 256: hybrids no better than base (<= 4/8 seeds below by > 1%) and dwells within 10%",
            dsm_ok and dwell_ok, "; ".join(parts))


# ============================================================================================ descriptive

def d1(d, t96) -> None:
    print("\nD1 test metric, seed means (calcium) or seed medians (fGn, hairpin)")
    for H in FGN_H:
        for n in FGN_N:
            row = {a: np.median([val(d, "fgn", H, s, n, a) for s in SEEDS8]) for a in ARMS}
            print(f"  fGn H = {H} n = {n:4d}: " + "  ".join(f"{a} {v:.4e}" for a, v in row.items()))
    for n in HP_N:
        row = {a: np.median([val(d, "hairpin", 0, s, n, a) for s in SEEDS8]) for a in ARMS}
        print(f"  hairpin n = {n:3d}: " + "  ".join(f"{a} {v:.5f}" for a, v in row.items()))
    for n in CAL_N:
        print(f"  calcium n = {n}: dataset: base / hybrid_window / hybrid_bigru | E96 mlp / window / transformer / bigru")
        for k in DATASETS:
            ours = " / ".join(f"{seed_mean(d, 'calcium', k, n, a):.4f}" for a in ARMS)
            theirs = " / ".join(f"{r96.seed_mean(t96, k, n, net):.4f}" for net in E96_NETS)
            print(f"    {k:2d}: {ours} | {theirs}")


def d2(d, t96) -> None:
    print("\nD2 calcium n = 512: share of the gap from the kernel (base) to the best E96 network closed by each hybrid")
    for k in DATASETS:
        b = seed_mean(d, "calcium", k, 512, "base")
        best = min(r96.seed_mean(t96, k, 512, net) for net in E96_NETS)
        parts = []
        for h in HYBRIDS:
            hv = seed_mean(d, "calcium", k, 512, h)
            parts.append(f"{h} {(b - hv) / (b - best):+.2f}" if np.isfinite(hv) and b != best else f"{h} nan")
        print(f"  k = {k:2d}: gap {b - best:+.4f}  " + "  ".join(parts))


def d_generation(d) -> None:
    print("\nGeneration (descriptive): fGn C(r) at r = 1, 2, 4, 8, 16, seed medians, against the exact values")
    for H in FGN_H:
        ex = exact_acf(H, 16)
        print(f"  H = {H}: exact " + " ".join(f"{ex[r]:+.4f}" for r in (1, 2, 4, 8, 16)))
        for n in FGN_N:
            for a in ARMS:
                cs = [parse_acf(val_str(d, "fgn", H, s, n, a, "gen_acf")) for s in SEEDS8]
                cs = [c for c in cs if len(c) > 16]
                print(f"    n = {n:4d} {a:13s} " + " ".join(f"{np.median([c[r] for c in cs]):+.4f}" for r in (1, 2, 4, 8, 16)))
    print("  hairpin: C(r) at r = 1, 8, 32, 64 and variance, seed medians")
    for n in HP_N:
        for a in ARMS:
            cs = [parse_acf(val_str(d, "hairpin", 0, s, n, a, "gen_acf")) for s in SEEDS8]
            cs = [c for c in cs if len(c) > 64]
            gv = np.median([val(d, "hairpin", 0, s, n, a, "gen_var") for s in SEEDS8])
            print(f"    n = {n:3d} {a:13s} " + " ".join(f"{np.median([c[r] for c in cs]):+.3f}" for r in (1, 8, 32, 64))
                  + f"  var {gv:.3f}")


def main() -> int:
    d = load()
    assert abs(exact_acf(0.7, 8)[8] - 0.081) < 5e-4 and abs(exact_acf(0.8, 8)[8] - 0.209) < 5e-4, "exact fGn formula"
    g15, m15 = gate_g1_g5(d)
    g2, m2 = gate_g2(d)
    g3, m3 = gate_g3(d)
    g4, m4 = gate_g4(d)
    print(f"G1/G5 hybrid checkpoint 0 = base: {m15} -> {'PASS' if g15 else 'FAIL'}")
    print(f"G2 frozen kernels: {m2} -> {'PASS' if g2 else 'FAIL'}")
    print(f"G3 coverage: {m3} -> {'PASS' if g3 else 'FAIL'}")
    print(f"G4 base = frozen metric: {m4} -> {'PASS' if g4 else 'FAIL'}")
    t96 = e96_table()
    p1_p9(d)
    p2(d, t96)
    p3(d, t96)
    print("  P4: NOT RUN (E99's synthetic rungs deferred by the amendment of 16 Dec 2026)")
    print("  P5: NOT RUN (no hybrid-pair arm in the amended design)")
    p6(d)
    p7(d)
    p8(d)
    d1(d, t96)
    d2(d, t96)
    print("\nD3 size of the correction in eps units: not recorded by the driver")
    d_generation(d)
    ok = g15 and g2 and g3 and g4
    print(f"\n(gates {'passed' if ok else 'FAILED: verdicts are provisional'})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
