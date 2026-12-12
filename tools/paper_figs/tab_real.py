#!/usr/bin/env python
"""The two real-data tables of draft.tex (appendices app:hairpin and app:calcium), from frozen outputs only.

    python tools/paper_figs/tab_real.py   # -> reports/paper-figures/twocol/tab_{hairpin,calcium}_dsm.tex

tab_hairpin_dsm: E98 (DNA hairpin, pymbar's optical-trap data): test DSM loss, seed medians over 8 seeds, n = 16 ... 256,
    the two kernels by EM and the four networks, with the best linear denoiser of the whole training pool.
tab_calcium_dsm: E96 (Spikefinder, ten datasets): per arm and n = 16 ... 512, the median over the datasets of the seed-mean
    test DSM loss divided by that of the dataset's best linear denoiser; last row, the number of datasets in which a kernel
    is the lowest of the six models. Loading, FAILED-cell handling and the seed means are the readers' (read_e98, read_e96).
Also prints the numbers quoted in the appendix text (seed counts, ratios), so every number there has a source.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "core"))
import read_e96 as r96
import read_e98 as r98

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tex_bold import bold_column_min

OUT = ROOT / "reports" / "paper-figures" / "twocol"
# 6 Dec 2026 (the user): no free mixture, DSM loss itself (calcium: mean over the datasets of the seed means, as tab:all).
ROWS = (("energy", "neural kernel", "337"), None,
        ("transformer", "transformer", "18{,}057"), ("bigru", "BiGRU", "15{,}169"), ("window", "window CNN", "5{,}505"),
        ("mlp", "global MLP", "26{,}016"))
NETS = ("transformer", "bigru", "window", "mlp")


def _head(sizes):
    cols = "c" * len(sizes)   # no parameter column: the two tables must fit one column (counts in the captions)
    return [rf"\begin{{tabular}}{{@{{}}l{cols}@{{}}}}", r"\toprule",
            r"$n$ & " + " & ".join(f"{n:,}".replace(",", "{,}") for n in sizes) + r"\\", r"\midrule"]


def _body(cells: dict) -> list[str]:
    """The model rows in ROWS order, the lowest printed entry of each column in bold (12 Dec 2026)."""
    arms = [r[0] for r in ROWS if r is not None]
    bold = dict(zip(arms, bold_column_min([cells[a] for a in arms])))
    out = []
    for r in ROWS:
        if r is None:
            out.append(r"\midrule")
            continue
        out.append(f"{r[1]} & " + " & ".join(bold[r[0]]) + r"\\")
    return out


def hairpin() -> str:
    k, n, ref, _ = r98.load()
    t = r98.table(k, n)
    t = t[t.level == -1]
    med = t.groupby(["arm", "n_req"]).value.median()
    sizes = sorted(t.n_req.unique())
    lines = _head(sizes) + _body({arm: [f"{med[(arm, s)]:.4f}" for s in sizes] for arm, *_ in filter(None, ROWS)})
    lm = float(ref[(ref.metric == "dsm") & (ref.level == -1)].drop_duplicates(["seed"], keep="last").value.median())
    lines += [r"\midrule", rf"linear & \multicolumn{{{len(sizes)}}}{{c}}{{{lm:.4f}}}\\", r"\bottomrule",
              r"\end{tabular}"]
    # numbers quoted in the text
    piv = t.pivot_table(index=["seed", "n_req"], columns="arm", values="value")
    print("E98 seeds (of 8) where the neural kernel is below each network, per n:")
    for s in sizes:
        x = piv.xs(s, level="n_req")
        print(f"  n={s}: " + ", ".join(f"{a} {int((x.energy < x[a]).sum())}" for a in NETS)
              + f"; free4 below energy {int((x.free4 < x.energy).sum())}")
    best_net = {s: min(med[(a, s)] for a in NETS) for s in sizes}
    print("  kernel vs best network median, relative gap: "
          + ", ".join(f"{s}: {1 - med[('energy', s)] / best_net[s]:.3f}" for s in sizes))
    print(f"  kernel at 16 = {med[('energy', 16)]:.4f}; networks at 256: "
          + ", ".join(f"{a} {med[(a, 256)]:.4f}" for a in NETS) + f"; best linear {lm:.4f}")
    return "\n".join(lines) + "\n"


def calcium() -> str:
    k, n, r = r96.load()
    t = r96.table(k, n)
    ref = r[(r.metric == "dsm") & (r.level == -1)].groupby("dataset").value.mean().reindex(r96.DATASETS)
    sizes = r96.SIZES
    d1 = pd.DataFrame({(s, a): [r96.seed_mean(t, ds, s, a) for ds in r96.DATASETS] for s in sizes for a in r96.ARMS},
                      index=pd.Index(r96.DATASETS, name="dataset"))
    ratio = {(a, s): float(np.nanmedian(d1[(s, a)].values / ref.values)) for a in r96.ARMS for s in sizes}
    lines = _head(sizes) + _body({arm: [f"{np.nanmean(d1[(s, arm)].values):.4f}" for s in sizes]
                                  for arm, *_ in filter(None, ROWS)})
    kern_low = []
    for s in sizes:
        best = d1[s].dropna(how="all").idxmin(axis=1)
        kern_low.append(int(best.isin(r96.KERNELS).sum()))
    lines += [r"\midrule", rf"linear & \multicolumn{{{len(sizes)}}}{{c}}{{{float(ref.mean()):.4f}}}\\", r"\bottomrule",
              r"\end{tabular}"]
    nk_low = [int(d1[s][[a for a in r96.ARMS if a != "free4"]].dropna(how="all").idxmin(axis=1).eq("energy").sum())
              for s in sizes]
    print("E96 datasets in which the NEURAL kernel is the lowest of the five models (no free mixture), per n:",
          dict(zip(sizes, nk_low)))
    print("E96 ratio to linear (median over datasets), neural kernel:", {s: round(ratio[("energy", s)], 3) for s in sizes})
    nan_cells = [(ds, s, a) for ds in r96.DATASETS for s in sizes for a in r96.ARMS if not np.isfinite(d1.loc[ds, (s, a)])]
    print("E96 datasets in which a kernel is lowest, per n:", dict(zip(sizes, kern_low)))
    print("  seed means missing (a FAILED or missing seed):", nan_cells)
    for s in sizes:
        print(f"  n={s}: datasets where the best kernel is below the best network: "
              f"{int((d1[s][list(r96.KERNELS)].min(axis=1) < d1[s][list(NETS)].min(axis=1)).sum())}")
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("tab_hairpin_dsm.tex", hairpin), ("tab_calcium_dsm.tex", calcium)):
        text = fn()
        (OUT / name).write_text(text)
        print(f"== {OUT / name}\n{text}")


if __name__ == "__main__":
    main()
