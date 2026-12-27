#!/usr/bin/env python
"""E155 — the predeclared read (experiments/registry/E155.json): gates G1, G2, G4, predictions P1-P8, D1-D4 (G3 is in the tests).

    python tools/core/read_e155.py --new outputs/hpc_E155 [--e145 outputs/hpc_E145/nets.csv] [--nets outputs/E147_read/chosen.csv] [--only fgn]

Medians over the seeds; ratios are taken within a seed. Exit status 1 if a gate fails. Predictions are printed verdicts.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "src")]
ARMS = ("kernel", "corr", "corr_all", "corr_fit", "filter", "power")
NEAR, NEAR0, FAR, GEN = (.4, .45, .55, .6), (.4, .45, .5, .55, .6), (.3, .35, .65, .7, .8, .9), (.3, .4, .6, .7, .8, .9)
KEY = ["family", "key", "seed", "n"]


def say(name, ok, text):
    print(f"{name} {'CONFIRMED' if ok else 'FALSIFIED'}  {text}")
    return bool(ok)


def acov(H, d=32):
    r = np.arange(d, dtype=float)
    return 0.5 * ((r + 1) ** (2 * H) - 2 * r ** (2 * H) + np.abs(r - 1) ** (2 * H))


def nums(s):
    return np.array([float(x) for x in str(s).split(";")])


def wide(d):
    return d.pivot_table(index=KEY, columns="arm", values="value")


def networks_from(n) -> pd.DataFrame:
    """E145's networks: per (H, seed, arm) the learning rate with the lowest validation loss."""
    n = n.copy()
    n["hurst"] = n.hurst.astype(float).round(4)
    n = n.drop_duplicates(["hurst", "seed", "arm", "lr"])
    n = n.loc[n.groupby(["hurst", "seed", "arm"]).val_excess.idxmin()]
    return n


def gates(d, part, want):
    k = d[d.arm == "kernel"]
    val = np.where(k.family == "fgn", k.get("replay", np.nan), k.value).astype(float)
    ref = k.frozen.astype(float)
    known = ref.notna()
    rel = np.abs(val[known] / ref[known] - 1)
    need = len(k) if part == "rest" else 40
    g1 = known.sum() == need and rel.max() < 1e-5
    print(f"G1 kernel arm against its stored loss: {known.sum()} of {need} cells, largest relative difference {rel.max():.1e}: {'PASS' if g1 else 'FAIL'}")
    have = set(d[KEY + ["arm"]].itertuples(index=False, name=None))
    gone = [(*c, a) for c in want for a in ARMS if (*c, a) not in have]
    g2 = not gone and len(d) == len(want) * len(ARMS) and np.isfinite(d.value).all()
    print(f"G2 rows {len(d)} of {len(want) * len(ARMS)}, missing {len(gone)} {gone[:3]}, all finite {bool(np.isfinite(d.value).all())}: {'PASS' if g2 else 'FAIL'}")
    return g1 and g2


def read_fgn(d, nets):
    k = d[d.arm == "kernel"].assign(key=lambda x: x.key.astype(float).round(4))
    b = k.merge(nets[nets.arm == "transformer"], left_on=["key", "seed"], right_on=["hurst", "seed"], suffixes=("", "_net"))
    g4 = len(b) == len(k) and (b.test_bundle == b.test_bundle_net).all()
    print(f"G4 test sequences are E145's: {int((b.test_bundle == b.test_bundle_net).sum())} of {len(k)}: {'PASS' if g4 else 'FAIL'}")
    w = wide(d.assign(key=d.key.astype(float).round(4))).reset_index(level=["family", "n"], drop=True)
    N = nets.pivot_table(index=["hurst", "seed"], columns="arm", values="excess").rename_axis(["key", "seed"])
    w = w.join(N, how="left")
    best = w[list(N.columns)].min(axis=1)
    med = w.groupby(level="key").median()
    print("\nexcess DSM x 1e3, median over the seeds\n" + (1e3 * med).round(4).to_string())
    low = (w["corr"] < best).groupby(level="key").sum()
    P = {}
    P["P1"] = say("P1", all(low[H] >= 7 for H in NEAR), "seeds with corr below every network: " + ", ".join(f"H {H} {low[H]}/8" for H in NEAR))
    P["P2"] = say("P2", med["corr"][.5] <= 2 * med["kernel"][.5] and low[.5] >= 7, f"H 0.5: corr / kernel {med['corr'][.5] / med['kernel'][.5]:.2f}, below every network in {low[.5]}/8")
    b8 = (w["corr"] < w["kernel"]).groupby(level="key").sum()
    P["P3"] = say("P3", all(b8[H] == 8 and med["corr"][H] <= .25 * med["kernel"][H] for H in FAR), "corr / kernel: " + ", ".join(f"H {H} {med['corr'][H] / med['kernel'][H]:.3f} ({b8[H]}/8)" for H in FAR))
    q = med["corr"] / med["power"]
    P["P4"] = say("P4", all(q[H] <= 2.5 for H in NEAR0), "corr / power law: " + ", ".join(f"H {H} {q[H]:.2f}" for H in NEAR0))
    g = d[d.gen_acov.notna()].copy()
    g["err"] = [float(np.abs(nums(r.gen_acov)[1:17] - acov(float(r.key))[1:17]).mean()) for r in g.itertuples()]
    e = g.pivot_table(index=["key", "seed"], columns="arm", values="err")
    c = (e["corr"] < e["kernel"]).groupby(level="key").sum()
    P["P8"] = say("P8", all(c[H] >= 7 for H in GEN), "generated C(1) to C(16) closer with corr: " + ", ".join(f"H {H} {c[H]}/8" for H in GEN))
    print("\ngeneration, mean |C(r) - exact| over r = 1..16, x 1e3\n" + (1e3 * e.groupby(level="key").median()).round(3).to_string())
    print("\nD1 seeds of 8 with corr below every network:", low.to_dict(), "\n   ratio best network / corr (medians):", (med[list(N.columns)].min(axis=1) / med["corr"]).round(2).to_dict())
    print("D2 reach chosen (counts):", {H: dict(x.reach.value_counts().sort_index()) for H, x in k.groupby("key")})
    from markov_score.autocorr_correction import BINS
    for H, x in k.groupby("key"):
        m = np.median([nums(s) for s in x.chain_acov], axis=0)
        ex = [np.average((acov(H) - m)[lo:hi + 1], weights=32 - np.arange(lo, hi + 1)) for lo, hi in BINS]
        print(f"   H {H}: gap, median {np.round(np.median([nums(s) for s in x.gap], axis=0), 4).tolist()} | exact {np.round(ex, 4).tolist()}")
    print("D3 medians relative to corr:", {a: (med[a] / med["corr"]).round(2).to_dict() for a in ("corr_all", "corr_fit", "filter", "power")})
    print("D4 share of the kernel's excess removed by corr (%):", (100 * (1 - med["corr"] / med["kernel"])).round(1).to_dict())
    return g4, P


def read_rest(d, chosen):
    w = wide(d)
    r = w.div(w["kernel"], axis=0)
    med, P = r.groupby(level=["family", "key", "n"]).median(), {}
    s = med.loc[["laplace", "field"], "corr"]
    P["P5"] = say("P5", (s <= 1.10).sum() >= 10 and s.max() <= 1.25, f"corr / kernel at most 1.10 in {(s <= 1.10).sum()} of {len(s)} cells, largest {s.max():.3f}")
    c = w.loc["calcium"].groupby(level=["key", "n"]).mean()
    m = {n: int((x["corr"] < x["kernel"]).sum()) for n, x in c.groupby(level="n")}
    P["P6"] = say("P6", m[512] >= 8, f"calcium, n 512: corr lower in {m[512]} of 10 data sets (every n: {m})")
    h = med.loc["hairpin", "corr"]
    P["P7"] = say("P7", (np.abs(h - 1) <= .01).all(), "hairpin, corr / kernel: " + ", ".join(f"n {n} {v:.4f}" for (_, n), v in h.items()))
    print("\nratio to the kernel, median over the seeds (calcium: over seeds and data sets)")
    print(r.groupby(level=["family", "n"]).median().round(4).to_string())
    print("\nmedian loss (laplace, field: excess DSM x 1e3; recordings: DSM)")
    q = w.groupby(level=["family", "n"]).median()
    print(q.mul([1e3 if f in ("laplace", "field") else 1.0 for f, _ in q.index], axis=0).round(4).to_string())
    k = d[d.arm == "kernel"]
    print("\nD2 reach chosen (counts):", {f"{f} {n}": dict(x.reach.value_counts().sort_index()) for (f, n), x in k.groupby(["family", "n"])})
    if chosen is not None:
        n = chosen[chosen.arm != "neural"].copy()
        n["key"] = [0.0 if f == "synth" else float(k) for f, k in zip(n.family, n.key.astype(str).where(n.family != "synth", "0"))]
        n["family"] = [k if f == "synth" else f for f, k in zip(chosen.loc[n.index, "family"], chosen.loc[n.index, "key"])]
        b = n.groupby(KEY).test.min().rename("net")
        j = w.reset_index().assign(key=lambda x: x.key.astype(float)).set_index(KEY).join(b, how="inner")
        print("\nD1 best network / corr (median) and seeds with corr, kernel below every network")
        for (f, nn), x in j.groupby(level=["family", "n"]):
            print(f"   {f} n {nn}: {(x.net / x['corr']).median():.3f}  corr {(x['corr'] < x.net).sum()}/{len(x)}  kernel {(x.kernel < x.net).sum()}/{len(x)}")
    return P


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--new", default=str(ROOT / "outputs/hpc_E155"))
    p.add_argument("--e145", default=str(ROOT / "outputs/hpc_E145/nets.csv"))
    p.add_argument("--nets", default="")
    p.add_argument("--only", choices=("fgn", "rest"))
    a = p.parse_args()
    import e155_autocorr_correction as e155
    ok, P = True, {}
    for part in ("fgn", "rest") if a.only is None else (a.only,):
        print(f"\n================ {part}")
        d = pd.read_csv(Path(a.new) / f"{part}.csv", low_memory=False)
        d["key"] = d.key.astype(float)
        ok &= gates(d, part, [(f, float(k), s, n) for f, k, s, n in e155.cells(e155.SETTINGS, part)])
        if part == "fgn":
            g, q = read_fgn(d, networks_from(pd.read_csv(a.e145, low_memory=False)))
            ok &= bool(g)
        else:
            q = read_rest(d, pd.read_csv(a.nets, low_memory=False, dtype={"key": str}) if a.nets else None)
        P.update(q)
    print("\nverdicts:", P, "\ngates:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
