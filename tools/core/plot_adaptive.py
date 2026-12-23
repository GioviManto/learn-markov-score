#!/usr/bin/env python
"""Loss against the number of training sequences, one panel per chain: the automatic fits against the hand-set kernel and the choice with a
validation set. E141 (evidence only) or E143 (three criteria).

    PYTHONPATH=src python tools/core/plot_adaptive.py e141 OUT.pdf
    PYTHONPATH=src python tools/core/plot_adaptive.py e143 OUT.pdf
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import figstyle as fs  # noqa: E402
import read_e139 as r139  # noqa: E402
import read_e141 as r141  # noqa: E402
import read_e143 as r143  # noqa: E402

PANELS = {"gauss": "Gaussian", "laplace": "Laplace", "field_T1": "Allen–Cahn, $T=1$", "field_T0.3": "Allen–Cahn, $T=0.3$",
          "hairpin": "DNA hairpin", "calcium3": "Calcium 3", "calcium7": "Calcium 7", "calcium8": "Calcium 8"}


def arms(which: str) -> list[tuple[str, str, str, str, pd.DataFrame]]:
    """(label, colour, line, marker, rows with dataset, seed, n, loss)"""
    out = r139.ROOT / "outputs"
    ref = r139.load(out / ("hpc_E139" if which == "e141" else "hpc_E143"))
    ref = ref[ref.grid == "ref"]
    base = [("hand-set kernel", fs.INK2, "--", "s", ref[(ref.family == "energy16") & (ref.by == "dsm")]),
            ("chosen on a validation set", fs.CAT[0], "-", "o", r139.auto(ref, "dsm"))]
    if which == "e141":
        return [*base, ("chosen by evidence", fs.CAT[1], "-", "^", r141.load(out / "hpc_E141"))]
    d = r143.load(out / "hpc_E143")
    style = {"evidence": (fs.CAT[1], "^"), "denoising": (fs.CAT[2], "D"), "noisy evidence": (fs.CAT[3], "v")}
    return [*base, *((f"chosen by {c}", col, "-", m, d[d.criterion == c]) for c, (col, m) in style.items())]


def draw(which: str, path: str):
    fs.apply()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica"], "mathtext.fontset": "dejavusans",
                         "axes.spines.top": True, "axes.spines.right": True, "xtick.direction": "in", "ytick.direction": "in"})
    series = arms(which)
    fig, axes = plt.subplots(2, 4, figsize=(fs.FULL_W, 3.5))
    for ax, (d, title) in zip(axes.flat, PANELS.items()):
        for label, col, ls, mk, t in series:
            q = t[t.dataset == d].groupby("n").loss.quantile([0.25, 0.5, 0.75]).unstack()
            ax.fill_between(q.index, q[0.25], q[0.75], color=col, alpha=0.15, lw=0)
            ax.plot(q.index, q[0.5], ls, color=col, marker=mk, label=label)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(t[t.dataset == d].n.unique()), [str(n) for n in sorted(t[t.dataset == d].n.unique())])
        ax.minorticks_off()
        if d in r139.SYN:
            ax.set_yscale("log")
        ax.set_title(title)
    axes[0, 0].set_ylabel("Excess loss")
    axes[1, 0].set_ylabel("Denoising loss")
    for ax in axes[1]:
        ax.set_xlabel("Training sequences $n$")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(h), bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout()
    fig.savefig(path)


if __name__ == "__main__":
    draw(sys.argv[1], sys.argv[2])
