#!/usr/bin/env python
"""The six networks against the neural kernel on the Laplace chain (draft.tex, appendix "Other networks"), from E87 only.

    PYTHONPATH=$PWD/src python tools/paper_figs/tab_networks.py   # -> reports/paper-figures/twocol/tab_networks.tex

One protocol: E87 trains E03's six networks (global MLP, window CNN, TCN, BiGRU, transformer, U-Net) and fits the neural
kernel by maximum likelihood (energy_clean, width 16) on the SAME clean training sequences, seeds 0-7,
n = 32, 128, 512, 2048, and scores every model on the same 2,048 test chains. Entries: median over the 8 seeds of the
test DSM loss above the Bayes loss (E89's rescoring, outputs/E89/dsm.csv), in units of 1e-3. The EM kernel of E56 is
NOT mixed in: its test chains differ from E87's.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tex_bold import bold_column_min

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "paper-figures" / "twocol"
ROWS = (("energy_clean", "neural kernel"), ("bigru", "BiGRU"), ("transformer", "transformer"), ("unet", "U-Net"),
        ("tcn", "TCN"), ("window", "window CNN"), ("mlp", "global MLP"))
NS = (32, 128, 512, 2048)


def load() -> pd.DataFrame:
    d = pd.read_csv(ROOT / "outputs" / "E89" / "dsm.csv")
    d = d[(d.source == "E87") & (d.cell == "laplace")]
    seeds = d.groupby(["arm", "n_chains"]).seed.nunique()
    for arm, _ in ROWS:
        for n in NS:
            if seeds.get((arm, n), 0) != 8:
                sys.exit(f"E87 {arm} n={n}: {seeds.get((arm, n), 0)} seeds, expected 8")
    return d


def _fmt(v: float) -> str:
    """Three significant digits, trailing zeros kept (13.0, 0.630), no trailing point (107)."""
    for lo, f in ((100, "{:.0f}"), (10, "{:.1f}"), (1, "{:.2f}"), (0.1, "{:.3f}")):
        if v >= lo:
            return f.format(v)
    return f"{v:.4f}" if v >= 0.01 else f"{v:.2e}"


def table(d: pd.DataFrame) -> str:
    med = d.groupby(["arm", "n_chains"]).excess.median() * 1e3
    lines = [r"\begin{tabular}{@{}l" + "c" * len(NS) + "@{}}", r"\toprule",
             r"$n$ & " + " & ".join(f"{n:,}".replace(",", "{,}") for n in NS) + r"\\", r"\midrule"]
    cells = bold_column_min([[_fmt(med[(arm, n)]) for n in NS] for arm, _ in ROWS])   # lowest in bold (12 Dec)
    for i, ((arm, name), row) in enumerate(zip(ROWS, cells)):
        if i == 1:
            lines.append(r"\midrule")
        lines.append(f"{name} & " + " & ".join(row) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    d = load()
    text = table(d)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tab_networks.tex").write_text(text)
    print(f"== {OUT / 'tab_networks.tex'}\n{text}")
    p = d.pivot_table(index=["n_chains", "seed"], columns="arm", values="excess")
    for arm, _ in ROWS[1:]:
        wins = (p["energy_clean"] < p[arm]).groupby("n_chains").sum().to_dict()
        print(f"neural kernel below {arm}: {wins} of 8 seeds")
    print("Bayes loss (median over seeds):", round(float(d.groupby("seed").bayes.first().median()), 4))


if __name__ == "__main__":
    main()
