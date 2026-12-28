#!/usr/bin/env python
"""E156 — the predeclared read (experiments/registry/E156.json): the BiGRU, the TCN and the U-Net on both synthetic chains.

Inputs (frozen): outputs/hpc_E156/{nets,rescore}.csv; E147's networks (with E147x where it exists) through read_e147; the
kernels of E152, by EM (main.csv) and by ML (clean.csv). The best network at each n is the best of six on the test data,
in the networks' favour. Writes outputs/E156_read/medians.csv. Exit status 1 if G1 or G2 fails.

    PYTHONPATH=src python tools/core/read_e156.py [--outputs DIR]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import read_e147 as r147  # noqa: E402

NEW = ("bigru", "tcn", "unet")
THREE = ("mlp", "transformer", "window")                    # E147's on the same bundles
CHAINS = ("laplace", "field")
NS = r147.NS
WANT = {("synth", k, s, n, a, z, lr) for a in NEW for z in ("S", "M", "L") for lr in (3e-3, 1e-3, 3e-4)
        for k in CHAINS for n in NS for s in range(16 if (k, n) == ("laplace", 2048) else 8)}


def gate_g1(nets):
    have = set(nets[r147.CELL + ["arm", "size", "lr"]].itertuples(index=False, name=None))
    finite = bool(np.isfinite(nets.test).all() and np.isfinite(nets.val).all())
    unique = len(nets) == len(have) and nets.init_hash.nunique() == len(nets)
    return have == WANT and finite and unique, f"{len(have & WANT)}/{len(WANT)} networks, extra {len(have - WANT)}, finite {finite}, starts all different {unique}"


def gate_g3(best, old):
    """The Laplace chain against laplace03: other training sets of the same law, medians within the larger quartile range."""
    def q(d):
        g = d[d.arm.isin(NEW) & (d.key == "laplace") & (d.n <= 512)].groupby(["arm", "n"]).test
        return pd.DataFrame({"med": g.median(), "iqr": g.quantile(0.75) - g.quantile(0.25)})
    m = q(best).join(q(old[old.family == "laplace03"]), rsuffix="_03")
    ok = (m.med - m.med_03).abs() <= m[["iqr", "iqr_03"]].max(axis=1)
    return bool(len(ok) == 9 and ok.sum() >= 7), f"{int(ok.sum())} of {len(ok)} points agree; ratio of medians {(m.med / m.med_03).min():.2f} to {(m.med / m.med_03).max():.2f}"


def six(best, old):
    """The chosen networks of the six architectures on the two chains, seeds 0-7."""
    d = pd.concat([best, old[(old.family == "synth") & old.arm.isin(THREE)]], ignore_index=True)
    return d[d.key.isin(CHAINS) & (d.seed < 8)]


def compare(nets6, kern):
    """Per chain and n: the best network, its median over the kernel's, the seeds in which the kernel is lower, the sequence ratio."""
    med = nets6.groupby(["key", "n", "arm"]).test.median()
    rows = []
    for key in CHAINS:
        curve = med.loc[key].groupby("n").min()
        for n in NS:
            arm = med.loc[key, n].idxmin()
            k = kern[(kern.dataset == key) & (kern.n == n)].set_index("seed").excess
            b = nets6[(nets6.key == key) & (nets6.n == n) & (nets6.arm == arm)].set_index("seed").test
            ratio, reached = r147.ratio_at(float(k.median()), curve, n)
            rows.append(dict(chain=key, n=n, best=arm, network=float(b.median()), kernel=float(k.median()), factor=float(b.median() / k.median()),
                             kernel_lower=int(sum(k[s] < b[s] for s in range(8))), sequences=ratio, reached=reached))
    return pd.DataFrame(rows).set_index(["chain", "n"])


def predictions(nets6, em, ml):
    med = nets6.groupby(["key", "n", "arm"]).test.median()
    lap, fld = em.loc["laplace"], em.loc["field"]
    seq = {(c, n): em.loc[(c, n), "sequences"] for c in CHAINS for n in (128, 512)}
    yield "P1", bool((lap.best[lap.index >= 128] == "bigru").all() and (lap.kernel_lower >= 7).all()), f"best {lap.best.to_dict()}, kernel lower {lap.kernel_lower.to_dict()}"
    d = {n: float(med["field", n, "bigru"] / med["field", n, "transformer"]) for n in NS}
    yield "P2", all(v < 1 for v in d.values()), f"BiGRU over transformer {({n: round(v, 2) for n, v in d.items()})}"
    big = fld.index >= 512
    yield "P3", bool((fld.kernel_lower[big] >= 7).all() and fld.kernel_lower[32] < 7), f"kernel lower {fld.kernel_lower.to_dict()}, factor {fld.factor.round(2).to_dict()}"
    yield "P4", all(1.5 <= v <= 5 and em.loc[k, "reached"] for k, v in seq.items()), f"{({k: round(v, 1) for k, v in seq.items()})}"
    low = ml.loc[[(c, n) for c in CHAINS for n in (32, 128)]]
    yield "P5", bool((ml.kernel_lower == 8).all() and ((low.sequences >= 10) | ~low.reached).all()), f"kernel lower {ml.kernel_lower.tolist()}, sequences {low.sequences.round(1).tolist()}, reached {low.reached.tolist()}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outputs", default=str(r147.ROOT / "outputs"))
    out = Path(ap.parse_args().outputs)
    nets, rescore = (pd.read_csv(out / "hpc_E156" / f"{f}.csv", low_memory=False) for f in ("nets", "rescore"))
    old = r147.labels(pd.read_csv(out / "hpc_E147/nets.csv", low_memory=False))
    if (out / "hpc_E147x").exists():
        old = r147.pool(old, r147.labels(pd.read_csv(out / "hpc_E147x/nets.csv", low_memory=False)))
    fails = 0
    for name, (ok, text) in (("G1", gate_g1(nets)), ("G2", r147.gate_g2(nets, rescore))):
        print(f"{name} {'PASS' if ok else 'FAIL'}: {text}")
        fails += not ok
    best, prev = r147.choose(nets), r147.choose(old)
    ok, text = gate_g3(best, prev)
    print(f"G3 {'PASS' if ok else 'FAIL'}: {text}")
    print("G4 points limited by the budget:\n" + r147.g5(best).to_string())
    nets6 = six(best, prev)
    main_, clean = (pd.read_csv(out / f"hpc_E152/{f}.csv", low_memory=False) for f in ("main", "clean"))
    em = compare(nets6, main_[(main_.failed == 0) & (main_.arm == "neural") & (main_.d == 32)])
    ml = compare(nets6, clean[clean.failed == 0])
    for name, ok, text in predictions(nets6, em, ml):
        print(f"{name} {'CONFIRMED' if ok else 'FALSIFIED'}: {text}")
    print("\nmedians over 8 seeds, x 1e-3\n" + (1e3 * nets6.groupby(["key", "arm", "n"]).test.median().unstack()).round(3).to_string())
    print("\nkernel by EM, from noisy sequences\n" + em.round(4).to_string() + "\n\nkernel by ML, from the networks' clean sequences\n" + ml.round(5).to_string())
    o = out / "E156_read"
    o.mkdir(exist_ok=True)
    pd.concat({"em": em, "ml": ml}, names=["kernel"]).to_csv(o / "medians.csv")
    best.drop(columns=["val_curve"], errors="ignore").to_csv(o / "chosen.csv", index=False)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
