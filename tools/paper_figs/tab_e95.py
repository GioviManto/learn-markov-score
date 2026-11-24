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
ROWS = (("site_energy", "site energy"), ("neural_kernel", "neural kernel"), ("tilted_spline", "tilted spline"),
        ("free_mixture", "free mixture"), ("loglinear", "log-linear 2-D"), ("mdn", "MDN"), ("shift_mixture", "shift mixture"),
        None, ("transformer", "transformer"), ("window", "window CNN"), ("mlp", "global MLP"), None,
        ("lmmse", "best linear"))


def fmt(v: float) -> str:
    return f"{v:.3g}" if v >= 0.01 else f"{v:.2g}"


def main() -> None:
    d = pd.concat([pd.read_csv(ROOT / "outputs" / f"hpc_E95_{c}" / "rows.csv") for c in CELLS], ignore_index=True)
    d = d[d.failed.fillna(0) == 0]
    med = d.groupby(["arm", "cell"]).excess.median().unstack()
    npar = d.groupby("arm").n_params.median()
    bayes = d.groupby("cell").bayes.median()
    lines = [r"\begin{tabular}{@{}lrcccc@{}}", r"\toprule",
             r" & param. & $\Theta=0.3$ & $0.5$ & $1$ & $2$\\", r"\midrule"]
    for r in ROWS:
        if r is None:
            lines.append(r"\midrule"); continue
        arm, name = r
        p = "" if arm == "lmmse" else f"{int(npar[arm]):,}".replace(",", "{,}")
        lines.append(f"{name} & {p} & " + " & ".join(fmt(1e3 * med.loc[arm, c]) for c in CELLS) + r"\\")
    lines += [r"\midrule", r"Bayes loss & & " + " & ".join(f"{bayes[c]:.3f}" for c in CELLS) + r"\\",
              r"\bottomrule", r"\end{tabular}"]
    out = ROOT / "reports" / "paper-figures" / "twocol" / "tab_field_dsm.tex"
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
