#!/usr/bin/env python
"""E145 — the predeclared read (experiments/registry/E145.json): gates G1-G4, predictions P1-P6, D1-D2.

Inputs (frozen): outputs/hpc_E145/nets.csv, outputs/hpc_E145_check/check.csv; for pairing and for the kernels, which are
not rerun, outputs/hpc_E83_h*/arms.csv, hpc_E108/arms.csv, hpc_E127_h*/arms.csv and E89/dsm.csv.

Writes outputs/E145_dsm/dsm.csv in E89's columns (source E145): one row per (H, seed, network), the learning rate with
the lowest validation loss, for Figure 5. Exit status 1 if a gate fails or a file is missing, else 0; the predictions are
printed verdicts and do not set it.

    PYTHONPATH=src python tools/core/read_e145.py [--outputs DIR]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "core"))
sys.path.insert(0, str(ROOT / "experiments"))
import read_e127 as r127  # noqa: E402

N = 2048
HURST = (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 0.9)
SEEDS = tuple(range(8))
NETS = ("window", "transformer", "mlp")
LRS = (3e-3, 1e-3, 3e-4)
CELL = ["hurst", "seed", "arm", "lr"]


def cells(rows: pd.DataFrame) -> pd.DataFrame:
    d = rows.copy()
    d["hurst"] = d.hurst.astype(float).round(4)
    return d.drop_duplicates(CELL if "lr" in d and d.lr.notna().all() else ["hurst", "seed", "arm"])


def gate_g1(new: pd.DataFrame, old: pd.DataFrame) -> tuple[bool, str]:
    """Every cell was validated and tested on the frozen bundles of E83 / E127 at its (H, seed)."""
    ref = cells(old[old.arm == "first"]).set_index(["hurst", "seed"])[["val_bundle", "test_bundle"]]
    want = {(H, s) for H in HURST for s in SEEDS}
    if not want <= set(ref.index):
        return False, f"no frozen reference for {sorted(want - set(ref.index))[:3]}"
    c = cells(new)
    bad = [(r.hurst, r.seed, r.arm) for r in c.itertuples() if (r.hurst, r.seed) not in ref.index
           or tuple(ref.loc[(r.hurst, r.seed)]) != (r.val_bundle, r.test_bundle)]
    return not bad and len(c) > 0, f"{len(c) - len(bad)}/{len(c)} cells on the frozen bundles" + (f", first bad {bad[0]}" if bad else "")


def gate_g2(new: pd.DataFrame, check: pd.DataFrame) -> tuple[bool, str]:
    """An independent run reproduces the same initial weights exactly and the test loss within 1e-6 relative."""
    a, b = cells(new).set_index(CELL), cells(check).set_index(CELL)
    msgs, ok = [], True
    for arm in NETS:
        k = (0.6, 0, arm, 1e-3)
        if k not in a.index or k not in b.index:
            ok = False
            msgs.append(f"{arm}: missing")
            continue
        x, y = a.loc[k], b.loc[k]
        rel = abs(y.excess - x.excess) / abs(x.excess)
        good = x.init_hash == y.init_hash and rel <= 1e-6
        ok &= bool(good)
        msgs.append(f"{arm}: start {'same' if x.init_hash == y.init_hash else 'DIFFERS'}, loss rel diff {rel:.1e}, "
                    f"weights {'identical' if x.weights_hash == y.weights_hash else 'not bit-identical'}")
    return ok, "; ".join(msgs)


def gate_g3(new: pd.DataFrame) -> tuple[bool, str]:
    have = set(map(tuple, cells(new[new.failed.fillna(0) == 0])[CELL].itertuples(index=False)))
    want = {(H, s, a, lr) for H in HURST for s in SEEDS for a in NETS for lr in LRS}
    finite = bool(np.isfinite(new.excess).all())
    return want <= have and finite, f"{len(want & have)}/{len(want)} cells, losses finite: {finite}"


def select(new: pd.DataFrame) -> pd.DataFrame:
    """Per (H, seed, network), every level of the learning rate with the lowest validation loss (never the test loss)."""
    c = cells(new)
    best = c.loc[c.groupby(["hurst", "seed", "arm"]).val_excess.idxmin(), CELL]
    d = new.copy()
    d["hurst"] = d.hurst.astype(float).round(4)
    return d.merge(best, on=CELL)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    out = Path(ap.parse_args(argv).outputs)

    def read(pattern):
        fs = sorted(out.glob(pattern))
        if not fs:
            raise FileNotFoundError(pattern)
        return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)

    try:
        new, check = read("hpc_E145/nets.csv"), read("hpc_E145_check/check.csv")
        e83, e108, e127 = read("hpc_E83_h*/arms.csv"), read("hpc_E108/arms.csv"), read("hpc_E127_h*/arms.csv")
        e89t = pd.read_csv(out / "E89" / "dsm.csv")
    except (FileNotFoundError, ValueError) as exc:
        print(f"E145 inputs missing: {exc}")
        return 1
    e83, e108, e127 = (d[d.n_chains == N] for d in (e83, e108, e127))

    g1, m1 = gate_g1(new, pd.concat([e83, e127], ignore_index=True))
    g2, m2 = gate_g2(new, check)
    g3, m3 = gate_g3(new)
    g4, m4 = r127.gate_g2(e83, e89t)
    for name, ok, msg in (("G1 same data as the frozen figure", g1, m1), ("G2 an independent run agrees", g2, m2),
                          ("G3 coverage", g3, m3), ("G4 E89's DSM formula reproduced", g4, m4)):
        print(f"{name}: {msg} -> {'PASS' if ok else 'FAIL'}")

    chosen = select(new)
    table = r127.dsm(chosen, "E145")
    dest = out / "E145_dsm"
    dest.mkdir(parents=True, exist_ok=True)
    table.to_csv(dest / "dsm.csv", index=False)
    print(f"wrote {dest / 'dsm.csv'}: {len(table)} fits")

    frozen = pd.concat([r127.dsm(e83, "E83"), r127.dsm(e108, "E108"), r127.dsm(e127, "E127")], ignore_index=True)
    ex = {a: r127.excess(table, a) for a in NETS}
    ex |= {k: r127.excess(frozen, k) for k in ("first", "pair")}
    old = {a: r127.excess(frozen, a) for a in NETS}
    med = {a: s.groupby(level=0).median() for a, s in ex.items()}
    omed = {a: s.groupby(level=0).median() for a, s in old.items()}

    def verdict(name, ok, msg):
        print(f"{name}: {msg} -> {'CONFIRMED' if ok else 'FALSIFIED'}")

    p1 = {a: r127.below(ex["first"], ex[a], 0.5) for a in NETS}
    verdict("P1 first-order kernel below each network at H = 1/2, seeds", all(v >= 7 for v in p1.values()), p1)
    p2 = {H: r127.below(ex["transformer"], ex["first"], H) for H in (0.45, 0.55)}
    verdict("P2 transformer below the first-order kernel, seeds", all(v >= 6 for v in p2.values()), p2)
    p3 = {H: min(med, key=lambda a, H=H: med[a].get(H, np.inf)) for H in (0.45, 0.55)}
    verdict("P3 lowest seed median is the pair kernel", all(v == "pair" for v in p3.values()), p3)
    p4 = {H: r127.below(ex["transformer"], ex["pair"], H) for H in (0.4, 0.6)}
    verdict("P4 transformer below the pair kernel, seeds", all(v >= 7 for v in p4.values()), p4)
    p5 = {a: [H for H in HURST if not med[a].get(H, np.inf) < omed[a].get(H, -np.inf)] for a in ("transformer", "window")}
    verdict("P5 new seed median below the old one at every H; exceptions", not any(p5.values()), p5)
    c = cells(chosen)
    cap = c.groupby("arm").at_cap.mean().to_dict()
    verdict("P6 selected fits on their last checkpoint, share", cap.get("transformer", 1) <= 0.1, {k: round(v, 3) for k, v in cap.items()})

    print("D1 seed median [25th, 75th percentile] of the DSM loss above the Bayes loss, x 1e-3")
    for a in ("first", "pair") + NETS:
        q = ex[a].groupby(level=0).quantile([0.25, 0.5, 0.75]).unstack() * 1e3
        print(f"  {a:12s}" + "  ".join(f"{H:g}: {q.loc[H, 0.5]:.3f} [{q.loc[H, 0.25]:.3f}, {q.loc[H, 0.75]:.3f}]" for H in q.index))
    print("D2 old seed median / new seed median: "
          + "; ".join(f"{a} " + ", ".join(f"{H:g}: {omed[a][H] / med[a][H]:.2f}" for H in med[a].index) for a in NETS))
    print("   learning rates chosen: " + str(c.groupby(["arm", "lr"]).size().to_dict()))
    return 0 if (g1 and g2 and g3 and g4) else 1


if __name__ == "__main__":
    raise SystemExit(main())
