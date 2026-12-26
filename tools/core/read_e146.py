#!/usr/bin/env python
"""E146 — the predeclared read (experiments/registry/E146.json): gates G1-G4, predictions P1-P6, D1-D4.

Inputs (frozen): outputs/hpc_E146_nets/{ref,nets}.csv, hpc_E146_hybrid/hybrid.csv, hpc_E146_memo/memo.csv with
averaged/arrays/, hpc_E146_check/check.csv; and, not rerun, the kernels and old networks of E128, E96, E100, E120, E121.

Writes outputs/E146_read/{nets,memo}.csv: the chosen fit per (family, key, n, seed, network), and one row per generated
set. Exit status 1 if a gate fails or a file is missing, else 0; the predictions are printed verdicts and do not set it.

    PYTHONPATH=src MSD_HAIRPIN_DIR=... python tools/core/read_e146.py [--outputs DIR]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "core"))

FORCES = (12.35, 12.55, 12.59, 12.77, 12.81, 13.02, 13.03, 13.20, 13.24, 13.25, 13.43, 13.44, 13.69, 13.94, 14.19, 14.41)
LRS = (3e-3, 1e-3, 3e-4)
NETS = {"hairpin": ("transformer", "window", "mlp"), "calcium": ("transformer", "bigru", "window", "mlp")}
KEYS = {"hairpin": FORCES, "calcium": tuple(range(1, 11))}
SEEDS = {"hairpin": tuple(range(8)), "calcium": tuple(range(4))}
SIZES = {"hairpin": (32, 934), "calcium": (16, 512)}
CELL = ["family", "key", "n", "seed", "arm", "lr"]
MEMO = {"laplace": (32, 128, 512, 2048), "hairpin": (16, 64, 256)}
HYBRIDS = ("base", "hybrid_bigru", "hybrid_window")


def want_nets():
    return {(f, float(k), n, s, a, lr) for f in NETS for k in KEYS[f] for n in SIZES[f] for s in SEEDS[f] for a in NETS[f] for lr in LRS}


def want_hybrid():
    out = {("calcium", float(k), n, s, a) for k in range(1, 11) for n in (16, 512) for s in range(4) for a in HYBRIDS}
    return out | {("fgn", H, 2048, s, a) for H in (0.6, 0.7, 0.8) for s in range(8) for a in HYBRIDS}


def want_memo():
    out = {(ds, n, s, a, "averaged") for ds, ns in MEMO.items() for n in ns for s in range(4) for a in NETS["hairpin"]}
    return out | {("laplace", 32, 0, a, "raw") for a in NETS["hairpin"]}


def gate_g1(ref, e128, e96ref):
    a = e128[(e128.arm == "lmmse") & (e128.level == -1)].assign(family="hairpin", key=lambda d: d.force)
    b = e96ref[e96ref.level == -1].assign(family="calcium", key=lambda d: d.dataset.astype(float))
    old = pd.concat([a, b]).assign(key=lambda d: d.key.round(4)).set_index(["family", "key", "seed"]).value
    new = ref.assign(key=ref.key.astype(float).round(4)).set_index(["family", "key", "seed"]).test
    want = {(f, round(float(k), 4), s) for f in KEYS for k in KEYS[f] for s in SEEDS[f]}
    if not want <= set(new.index):
        return False, f"{len(want - set(new.index))} of {len(want)} cells missing"
    rel = float((new / old.reindex(new.index) - 1).abs().max(skipna=False))
    return bool(rel <= 1e-9), f"{len(new)} cells, largest relative difference {rel:.1e}"


def gate_g2(nets, check):
    a, b = (d.assign(key=d.key.astype(float)).set_index(CELL) for d in (nets, check))
    want = {("hairpin", 13.24, 32, 0, x, 1e-3) for x in NETS["hairpin"]} | {("calcium", 7.0, 16, 0, x, 1e-3) for x in NETS["calcium"]}
    if not (want <= set(a.index) and want <= set(b.index)):
        return False, "cells missing"
    k = sorted(want)
    rel = float((b.loc[k].test / a.loc[k].test - 1).abs().max())
    same = bool((a.loc[k].init_hash == b.loc[k].init_hash).all())
    bits = int((a.loc[k].weights_hash == b.loc[k].weights_hash).sum())
    return same and rel <= 1e-6, f"start {'same' if same else 'DIFFERS'}, loss rel diff at most {rel:.1e}, {bits}/{len(k)} weights identical"


def gate_g3(nets, hybrid, memo):
    ok_n = nets[nets.failed.fillna(0) == 0]
    have_n = set(map(tuple, ok_n.assign(key=ok_n.key.astype(float))[CELL].itertuples(index=False)))
    have_h = set(map(tuple, hybrid.assign(key=hybrid.key.astype(float))[["family", "key", "n", "seed", "arm"]].itertuples(index=False)))
    f = memo[(memo.kind == "mem") & (memo.failed.fillna(0) == 0)]
    have_m = {k for k, g in f.groupby(["dataset", "n", "seed", "arm", "weights"]) if set(g.which) == {"selected", "last"}}
    parts = [(len(want & have), len(want)) for want, have in ((want_nets(), have_n), (want_hybrid(), have_h), (want_memo(), have_m))]
    finite = bool(np.isfinite(nets.test).all() and np.isfinite(hybrid.test).all() and np.isfinite(memo[memo.kind == "curve"].test_dsm).all())
    return all(a == b for a, b in parts) and finite, f"nets {parts[0]}, hybrid {parts[1]}, memo {parts[2]}, losses finite: {finite}"


def gate_g4(hybrid, memo, e100, e120):
    b, f = (d[d.arm == "base"].assign(key=lambda x: x.key.astype(float)).set_index(["family", "key", "n", "seed"]).test for d in (hybrid, e100))
    r1 = float((b / f.reindex(b.index) - 1).abs().max(skipna=False)) if len(b) else np.inf
    k = ["dataset", "n", "seed", "arm", "step"]
    raw = memo[(memo.kind == "curve") & (memo.weights == "raw")].set_index(k).test_dsm
    old = e120[e120.kind == "curve"].set_index(k).test_dsm.reindex(raw.index)
    r2 = float((raw / old - 1).abs().max(skipna=False)) if len(raw) else np.inf
    return bool(r1 <= 1e-9 and r2 <= 1e-4), f"base arm against E100 {r1:.1e} ({len(b)} cells); raw weights against E120 {r2:.1e} ({len(raw)} checkpoints)"


def select(nets):
    """Per (family, key, n, seed, network) the learning rate with the lowest validation loss (never the test loss)."""
    d = nets.assign(key=nets.key.astype(float)).reset_index(drop=True)
    return d.loc[d.groupby(["family", "key", "n", "seed", "arm"]).val.idxmin()]


def pooled(d, key):
    d = d[(d.metric == "dsm") & (d.level == -1)]
    d = d[d.neuron == -1] if "neuron" in d else d
    return d.assign(key=d[key].astype(float), n=d.n_req, test=d.value)


def table(d):
    return d.pivot_table(index=["key", "n", "seed"], columns="arm", values="test", dropna=False)


def memo_rows(folder: Path, cells):
    import nn_control as nc
    rows = []
    for ds, n, s in cells:
        data = nc.cell_data(ds, n, s)
        for arm in NETS["hairpin"]:
            z = np.load(folder / f"{ds}_n{n}_s{s}_{arm}.npz")
            rows += [dict(ds=ds, n=n, seed=s, arm=arm, which=w, **nc.score(z[f"{w}_G"], z[f"{w}_d1"], data)) for w in ("selected", "last")]
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    out = Path(ap.parse_args(argv).outputs)
    pd.set_option("display.width", 200)

    def read(*names):
        return pd.concat([pd.read_csv(out / n, low_memory=False) for n in names], ignore_index=True)
    try:
        ref, nets = read("hpc_E146_nets/ref.csv"), read("hpc_E146_nets/nets.csv")
        hybrid, memo, check = read("hpc_E146_hybrid/hybrid.csv"), read("hpc_E146_memo/memo.csv"), read("hpc_E146_check/check.csv")
        e128, e96n = read("hpc_E128/e128.csv"), read("hpc_E96_nets/nets.csv")
        e96k, e96r = read("hpc_E96_kern_a/kernels.csv", "hpc_E96_kern_b/kernels.csv"), read("hpc_E96_ref/ref.csv")
        e100, e120 = read("hpc_E100/e100.csv"), read("hpc_E120_laplace/laplace.csv")
    except (FileNotFoundError, ValueError) as exc:
        print(f"E146 inputs missing: {exc}")
        return 1
    gates = {"G1 same windows and noise": gate_g1(ref, e128, e96r), "G2 an independent run agrees": gate_g2(nets, check),
             "G3 coverage": gate_g3(nets, hybrid, memo), "G4 the average does not change the training": gate_g4(hybrid, memo, e100, e120)}
    for name, (ok, msg) in gates.items():
        print(f"{name}: {msg} -> {'PASS' if ok else 'FAIL'}")
    if not gates["G3 coverage"][0]:
        return 1                                     # the verdicts need every cell

    chosen = select(nets)
    dest = out / "E146_read"
    dest.mkdir(parents=True, exist_ok=True)
    chosen.to_csv(dest / "nets.csv", index=False)

    def verdict(name, ok, msg):
        print(f"{name}: {msg} -> {'CONFIRMED' if ok else 'FALSIFIED'}")

    new = {f: table(chosen[chosen.family == f]) for f in NETS}
    old = {"hairpin": table(pooled(e128, "force")), "calcium": table(pooled(e96n, "dataset"))}
    new["hairpin"]["kernel"] = old["hairpin"].energy.reindex(new["hairpin"].index)
    k96 = pooled(e96k[e96k.arm == "energy"], "dataset").set_index(["key", "n", "seed"]).test
    new["calcium"]["kernel"] = k96.reindex(new["calcium"].index)
    hy = hybrid[hybrid.family == "calcium"].assign(key=lambda d: d.key.astype(float))
    for a in HYBRIDS[1:]:
        new["calcium"][a] = hy[hy.arm == a].set_index(["key", "n", "seed"]).test.reindex(new["calcium"].index)

    h, H = new["hairpin"], list(NETS["hairpin"])
    wins = h[H].gt(h.kernel, axis=0).groupby(level=["key", "n"]).sum()
    p1 = int((wins.xs(32, level="n")[H].min(axis=1) >= 7).sum())
    verdict("P1 hairpin n = 32, kernel below each network in >= 7/8 seeds, forces of 16", p1 >= 12, p1)
    med = h.groupby(level=["key", "n"]).median()
    big = med.xs(934, level="n")
    p2 = int((big.kernel < big[H].min(axis=1)).sum())
    verdict("P2 hairpin n = 934, forces where the kernel's median is lowest (fewer than 12)", p2 < 12, p2)
    c, C = new["calcium"].groupby(level=["key", "n"]).median(), list(NETS["calcium"])
    c16, c512 = c.xs(16, level="n"), c.xs(512, level="n")
    p3 = int((c16.hybrid_bigru < c16[C].min(axis=1)).sum())
    verdict("P3 calcium n = 16, datasets where hybrid_bigru is below every network", p3 >= 7, p3)
    p4 = (int((c512.hybrid_bigru < c512[C].min(axis=1)).sum()), int((c512.hybrid_bigru < c512.kernel).sum()))
    verdict("P4 calcium n = 512, datasets where hybrid_bigru is below the best network, below its kernel", p4[0] >= 5 and p4[1] == 10, p4)
    m = memo_rows(out / "hpc_E146_memo" / "averaged" / "arrays", [(ds, n, s) for ds, ns in MEMO.items() for n in ns for s in range(4)])
    m.to_csv(dest / "memo.csv", index=False)
    mm = m.groupby(["which", "ds", "arm", "n"])[["sd", "nn_train", "nn_fresh", "ratio_train", "ratio_fresh", "pull", "f_mem"]].median()
    p5 = {n: round(float(mm.loc[("selected", "laplace", "transformer", n), "sd"]), 3) for n in (512, 2048)}
    verdict("P5 transformer's standard deviation in [0.96, 1.04]", all(0.96 <= v <= 1.04 for v in p5.values()), p5)
    p6 = {a: round(float(mm.loc[("last", "laplace", a, 32), "pull"]), 3) for a in H}
    verdict("P6 pull at n = 32 after long training", p6["mlp"] < 0.9 and p6["transformer"] < 0.9 and 0.97 <= p6["window"] <= 1.03, p6)

    for f in NETS:
        x = new[f].groupby(level=["key", "n"]).median()
        o = old[f].groupby(level=["key", "n"]).median().reindex(x.index)
        a = list(NETS[f])
        x["kernel_margin"] = x[a].min(axis=1) - x.kernel
        print(f"\nD1 {f}: seed medians of the test DSM loss\n{x.swaplevel().sort_index().round(4).to_string()}")
        print(f"D1 {f}: old / new, median over {'forces' if f == 'hairpin' else 'datasets'}\n"
              + (o[a] / x[a]).groupby(level="n").median().round(4).to_string())
    old100 = e100[e100.arm.isin(HYBRIDS)].assign(key=lambda d: d.key.astype(float))
    j = hybrid.assign(key=hybrid.key.astype(float)).merge(old100, on=["family", "key", "n", "seed", "arm"], suffixes=("", "_raw"))
    print("\nD2 hybrids, averaged and raw: seed medians\n" + j.groupby(["family", "n", "key", "arm"])[["test", "test_raw"]].median().unstack().round(4).to_string())
    if "gen_acf" in j:
        g = j[j.family == "fgn"]
        c8 = g.assign(c8=g.gen_acf.str.split(";").str[8].astype(float), c8_raw=g.gen_acf_raw.str.split(";").str[8].astype(float))
        print("D2 fractional noise, C(8) of the generated sequences\n" + c8.groupby(["key", "arm"])[["c8", "c8_raw"]].median().round(3).to_string())
    print(f"\nD3 memorization, averaged weights (largest difference from the stored distances {m.check.max():.1e})\n{mm.round(3).to_string()}")
    print("\nD4 learning rates chosen, share on the last checkpoint\n"
          + chosen.groupby(["family", "n", "arm", "lr"]).size().unstack(fill_value=0).join(
              chosen.groupby(["family", "n", "arm"]).at_cap.mean().round(3)).to_string())
    return 0 if all(ok for ok, _ in gates.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
