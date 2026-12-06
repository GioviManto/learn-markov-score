#!/usr/bin/env python
"""The Allen-Cahn table from E95 alone (one protocol, DSM loss): excess DSM loss x 1e3 of every model at the four
temperatures, medians over the 8 seeds, and the Bayes loss per temperature. Reads the frozen outputs/hpc_E95_*/rows.csv.

    python tools/paper_figs/tab_e95.py  ->  reports/paper-figures/twocol/tab_field_dsm.tex
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CELLS = ("T0.3_h1_L32", "T0.5_iso_L32", "T1_iso_L32", "T2_iso_L32")
ROWS = (("neural_kernel", "neural kernel"), ("shift_mixture", "mixture"), None, ("transformer", "transformer"),
        ("window", "window CNN"), ("mlp", "global MLP"), None, ("lmmse", "linear"))
# 6 Dec 2026 (the user): the body's models only (no site energy, spline, free mixture, log-linear, MDN), DSM loss itself
# as in tab:all, no parameter column. The other E95 arms stay in the frozen rows.


def fmt(v: float) -> str:
    return f"{v:.3g}" if v >= 0.01 else f"{v:.2g}"


def main() -> None:
    d = pd.concat([pd.read_csv(ROOT / "outputs" / f"hpc_E95_{c}" / "rows.csv") for c in CELLS], ignore_index=True)
    d = d[d.failed.fillna(0) == 0]
    bayes = d.groupby("cell").bayes.median()
    dsm = d.groupby(["arm", "cell"]).dsm.median().unstack()
    shown = CELLS[1:]   # Theta = 0.3 is in tab:all (E93's EM run of the same cell; E95's own differs in the 4th decimal)
    models = [r[0] for r in ROWS if r is not None and r[0] != "lmmse"]
    lines = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"$\Theta$ & $0.5$ & $1$ & $2$\\", r"\midrule"]
    for r in ROWS:
        if r is None:
            lines.append(r"\midrule"); continue
        arm, name = r
        cells = []
        for c in shown:
            v = f"{dsm.loc[arm, c]:.4f}"
            cells.append(rf"\textbf{{{v}}}" if arm in models and dsm.loc[arm, c] == dsm.loc[models, c].min() else v)
        lines.append(f"{name} & " + " & ".join(cells) + r"\\")
    lines += [r"\midrule", r"Bayes loss & " + " & ".join(f"{bayes[c]:.4f}" for c in shown) + r"\\",
              r"\bottomrule", r"\end{tabular}"]
    out = ROOT / "reports" / "paper-figures" / "twocol" / "tab_field_dsm.tex"
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
