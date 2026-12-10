#!/usr/bin/env python
"""Read E111 (position-dependent kernels: generation and extrapolation) exactly as registered (E111.json).

Written on 10 Dec 2026 before any E111 output existed. Inputs: outputs/hpc_E111_*/{e111,bundles}.csv; for G1 E68's
frozen outputs/hpc_E68_*/arms.csv.

    PYTHONPATH=src python tools/core/read_e111.py        # prints G1-G3, P1-P6, D1; writes outputs/E111_read/*.csv

Generation compares the E64-sampler rows (arm names without the `_chain` suffix); `<arm>_chain` rows (ancestral draws
from the learned kernels) are descriptive. Ratio to floor = the arm's metric over the exact-vs-exact value of the same
(cell, seed, n, L). Seed-paired counts; a missing or failed cell counts against the prediction.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "E111_read"
SEEDS = range(8)
BIG = 2048
SHORT, LONG = 32, 128
CHAINS = ("stationary", "drift10", "switch05", "periodic8", "periodic12")
EXTRAP = ("stationary", "periodic8", "periodic12")
E68_ARM = {"shared_energy": "shared_energy", "site_rel": "site_energy"}
NETS = ("window", "window_pos", "transformer", "transformer_abs")
AWARE = {"drift10": "site_rel", "switch05": "site_rel", "periodic8": "site_fourier"}


def _load(pattern, name):
    fs = sorted(glob.glob(str(ROOT / "outputs" / pattern / name)))
    return pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True) if fs else None


def load():
    d = _load("hpc_E111_*", "e111.csv")
    if d is None:
        raise SystemExit("no outputs/hpc_E111_*/e111.csv yet")
    key = ["cell", "seed", "n", "arm", "L", "kind"]
    if d.duplicated(key).any():
        raise SystemExit(f"duplicate rows across job folders: {d[d.duplicated(key)][key].head()}")
    return d, _load("hpc_E111_*", "bundles.csv")


def val(d, kind, cell, s, n, arm, L, col):
    r = d[(d.kind == kind) & (d.cell == cell) & (d.seed == s) & (d.n == n) & (d.arm == arm) & (d.L == L)]
    return float(r[col].iloc[0]) if len(r) else np.nan


def gen(d, cell, s, arm, L, col="link_sw2", n=BIG):
    return val(d, "gen", cell, s, n, arm, L, col)


def exc(d, cell, s, arm, L, n=BIG):
    return val(d, "dsm", cell, s, n, arm, L, "excess")


def ratio(d, cell, s, arm, L, col="link_sw2", n=BIG):
    return gen(d, cell, s, arm, L, col, n) / gen(d, cell, s, "exact", L, col, n)


def smed(vals):
    v = list(vals)
    return float(np.median(v)) if v and all(np.isfinite(v)) else np.nan


def g1(d) -> dict:
    out = {}
    for cell in ("stationary", "drift10", "switch05"):
        ref = _load(f"hpc_E68_{cell}", "arms.csv")
        ok = tot = 0
        for arm, arm68 in E68_ARM.items():
            for n in sorted(d.n.unique()):
                for s in SEEDS:
                    tot += 1
                    mine = val(d, "dsm", cell, s, n, arm, SHORT, "risk_pooled")
                    r = ref[(ref.arm == arm68) & (ref.seed == s) & (ref.n_chains == n)] if ref is not None else []
                    if len(r) and np.isfinite(mine):
                        theirs = float(r.risk_pooled.iloc[0])
                        ok += int(abs(mine - theirs) <= 1e-4 * abs(theirs))
        out[cell] = (ok, tot, tot > 0 and ok >= 0.9 * tot)
    return out


def g2(d) -> dict:
    out = {}
    for cell in CHAINS:
        for L in (SHORT,) + ((LONG,) if cell in EXTRAP else ()):
            w = sum(1 for s in SEEDS if ratio(d, cell, s, "oracle", L) <= 1.5)
            out[(cell, L)] = (w, len(SEEDS), w >= 7)
    return out


def g3(b) -> dict:
    out = {}
    for cell in ("periodic8", "periodic12"):
        for L in (SHORT, LONG):
            r = b[(b.kind == "test") & (b.cell == cell) & (b.seed == 0) & (b.L == L)] if b is not None else []
            v = float(r.ref_check_rel.iloc[0]) if len(r) else np.nan
            out[(cell, L)] = (v, bool(np.isfinite(v) and v <= 1e-4))
    return out


def predictions(d) -> dict:
    P = {}
    det, ok = {}, True
    for cell, arm in AWARE.items():
        w = sum(1 for s in SEEDS if gen(d, cell, s, arm, SHORT) < gen(d, cell, s, "shared_energy", SHORT))
        det[cell] = (arm, w)
        ok &= w >= 7
    P["P1"] = (ok, det)

    det, ok = {}, True
    for cell, arm in AWARE.items():
        w = sum(1 for s in SEEDS
                if all(gen(d, cell, s, arm, SHORT) < gen(d, cell, s, net, SHORT) for net in NETS))
        det[cell] = (arm, w)
        ok &= w >= 6
    P["P2"] = (ok, det)

    cell = "periodic8"
    grow = {a: [exc(d, cell, s, a, LONG) / exc(d, cell, s, a, SHORT) for s in SEEDS]
            for a in ("site_fourier", "site_rel", "site_abs")}
    w_f = sum(1 for g in grow["site_fourier"] if g <= 1.25)
    w_r = sum(1 for g in grow["site_rel"] if g >= 2)
    w_a = sum(1 for g in grow["site_abs"] if g >= 2)
    P["P3"] = (w_f >= 6 and w_r >= 6 and w_a >= 6,
               {"fourier<=1.25x": w_f, "rel>=2x": w_r, "abs>=2x": w_a,
                "median growth": {a: round(smed(g), 3) for a, g in grow.items()}})

    cell = "stationary"
    sh = smed(exc(d, cell, s, "shared_energy", LONG) for s in SEEDS) / smed(exc(d, cell, s, "shared_energy", SHORT) for s in SEEDS)
    ab = smed(exc(d, cell, s, "site_abs", LONG) for s in SEEDS) / smed(exc(d, cell, s, "site_abs", SHORT) for s in SEEDS)
    P["P4"] = (bool(sh <= 1.05 and ab >= 1.5), {"shared L128/L32": round(sh, 3), "site_abs L128/L32": round(ab, 3)})

    cell = "periodic12"
    w = sum(1 for s in SEEDS if exc(d, cell, s, "site_fourier", SHORT) < exc(d, cell, s, "shared_energy", SHORT))
    P["P5"] = (w >= 6, {"fourier<shared": w})

    cell = "periodic8"
    r32 = smed(ratio(d, cell, s, "transformer_abs", SHORT) for s in SEEDS)
    r128 = smed(ratio(d, cell, s, "transformer_abs", LONG) for s in SEEDS)
    P["P6"] = (bool(np.isfinite(r32) and r128 >= 1.5 * r32), {"ratio L32": round(r32, 3), "ratio L128": round(r128, 3)})
    return P


def summary(d) -> pd.DataFrame:
    g = d[d.kind == "gen"].copy()
    ex = g[g.arm == "exact"].set_index(["cell", "seed", "n", "L"])
    for col in ("link_sw2", "pair_sw2", "var_err", "corr_err"):
        g[f"{col}_ratio"] = g[col].to_numpy() / ex[col].reindex(pd.MultiIndex.from_frame(g[["cell", "seed", "n", "L"]])).to_numpy()
    s = g.groupby(["cell", "n", "L", "arm"])[["link_sw2_ratio", "pair_sw2_ratio", "var_err", "corr_err"]].median()
    e = d[d.kind == "dsm"].groupby(["cell", "n", "L", "arm"])["excess"].median()
    return s.join(e, how="outer")


def main() -> None:
    d, b = load()
    print(f"E111: {len(d)} rows")
    print("\nG1 (E68 reproduction, risk_pooled within 1e-4 relative):")
    for c, (ok, tot, p) in g1(d).items():
        print(f"  {c:10s} {ok}/{tot} -> {'PASS' if p else 'FAIL'}")
    print("\nG2 (oracle link_sw2 within 1.5 x exact-vs-exact in >= 7/8 seeds):")
    for k, (w, t, p) in g2(d).items():
        print(f"  {k}: {w}/{t} -> {'PASS' if p else 'FAIL'}")
    print("\nG3 (reference 601 vs 1201 points within 1e-4):")
    for k, (v, p) in g3(b).items():
        print(f"  {k}: {v:.2e} -> {'PASS' if p else 'FAIL'}")
    print("\nPredictions:")
    for name, (ok, det) in predictions(d).items():
        print(f"  {name}: {'CONFIRMED' if ok else 'FALSIFIED'}  {det}")
    OUT.mkdir(parents=True, exist_ok=True)
    s = summary(d)
    s.to_csv(OUT / "summary.csv")
    with pd.option_context("display.width", 220, "display.max_rows", 1000, "display.float_format", "{:.4f}".format):
        print("\nD1 seed medians (generation ratios to floor; denoising excess):\n" + s.to_string())


if __name__ == "__main__":
    sys.exit(main())
