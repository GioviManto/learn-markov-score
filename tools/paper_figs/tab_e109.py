#!/usr/bin/env python
"""Generation with the paper's two best models (E109; Jerome, 9 Dec 2026), from E109's frozen output only.

    PYTHONPATH=$PWD/src python tools/paper_figs/tab_e109.py [--metric pair_sw2]
        -> reports/paper-figures/twocol/tab_e109_gen.tex (windows of d = 32, the training length)
           reports/paper-figures/twocol/tab_e109_gen_d128.tex (d = 128: both models trained at d = 32)

Every entry is a distance between generated and held-out test windows; the default is the sliced 2-Wasserstein distance
between the laws of consecutive pairs (a_k, a_{k+1}), the metric of E109's predictions. Rows: the neural kernel and the
transformer of Table 1, both through the same reverse diffusion (E64's sampler, common random numbers), and a floor: on
synthetic data the same sampler with the exact score, on real data held-out validation windows (d = 32 only). Columns:
each dataset at its few/many training-set sizes. Aggregation is the reader's (tools/core/read_e109.py, summary): the
median over seeds; calcium the median over its 4 seeds per recording, then the median over the 10 recordings. The lower
of the two models in each column is in bold. table* width (ten columns).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "core"))
import read_e109 as r109

OUT = ROOT / "reports" / "paper-figures" / "twocol"
DATASETS = ("laplace", "field", "hairpin", "calcium", "alanine")
HEADS = {"laplace": "Laplace", "field": "Allen--Cahn", "hairpin": "hairpin", "calcium": "calcium",
         "alanine": "alanine"}
MODELS = (("kernel", "neural kernel"), ("transformer", "transformer"))
FLOOR = {"laplace": ("exact", "exact score"), "field": ("exact", "exact score"), "hairpin": ("heldout", "held-out data"),
         "calcium": ("heldout", "held-out data"), "alanine": ("heldout", "held-out data")}


def fmt(v: float) -> str:
    if not np.isfinite(v):
        return "--"
    if v >= 1e-2:
        return f"{v:.3f}"
    m, e = f"{v:.2e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def values(s, L: int, metric: str) -> dict:
    out = {}
    for ds in DATASETS:
        for n in r109.SIZES[ds]:
            for arm in ("kernel", "transformer", FLOOR[ds][0]):
                try:
                    out[(ds, n, arm)] = float(s.loc[(ds, n, L, arm), metric])
                except KeyError:
                    out[(ds, n, arm)] = np.nan
    return out


def table(vals: dict, with_floor: bool) -> str:
    cols = [(ds, n) for ds in DATASETS for n in r109.SIZES[ds]]
    rules = "".join(rf"\cmidrule({'l' if i == len(DATASETS) - 1 else 'lr'}){{{2 + 2 * i}-{3 + 2 * i}}}"
                    for i in range(len(DATASETS)))
    lines = [r"\begin{tabular}{@{}l" + "c" * len(cols) + r"@{}}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{HEADS[d]}}}" for d in DATASETS) + r"\\", rules,
             r"$n$ & " + " & ".join(f"{n:,}".replace(",", "{,}") for _, n in cols) + r"\\", r"\midrule"]
    for arm, name in MODELS:
        cells = []
        for col in cols:
            v, other = vals[(*col, arm)], vals[(*col, "transformer" if arm == "kernel" else "kernel")]
            s = fmt(v)
            cells.append(rf"\textbf{{{s}}}" if np.isfinite(v) and np.isfinite(other) and v < other else s)
        lines.append(f"{name} & " + " & ".join(cells) + r"\\")
    if with_floor:
        lines.append(r"\midrule")
        lines.append("floor & " + " & ".join(fmt(vals[(ds, n, FLOOR[ds][0])]) for ds, n in cols) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--metric", default="pair_sw2",
                    choices=["pair_sw2", "w1", "acf_err", "cross_err", "sw2", "energy"])
    args = ap.parse_args()
    s = r109.summary(r109.load())
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.metric == "pair_sw2" else f"_{args.metric}"
    for L, name in ((32, f"tab_e109_gen{suffix}.tex"), (128, f"tab_e109_gen_d128{suffix}.tex")):
        vals = values(s, L, args.metric)
        text = table(vals, with_floor=True)
        (OUT / name).write_text(text)
        print(f"== {OUT / name}  ({args.metric}, d = {L}; floor: exact score on synthetic data"
              f"{', held-out windows on real data' if L == 32 else ''})\n{text}")
        for ds in DATASETS:
            for n in r109.SIZES[ds]:
                k, t = vals[(ds, n, "kernel")], vals[(ds, n, "transformer")]
                print(f"  {ds:8s} n={n:5d}: kernel / transformer = {k / t:.3f}")


if __name__ == "__main__":
    main()
