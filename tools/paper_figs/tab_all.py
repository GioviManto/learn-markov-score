#!/usr/bin/env python
"""One table for every experiment that has all five models (draft.tex, tab:all), from frozen outputs only.

    PYTHONPATH=$PWD/src python tools/paper_figs/tab_all.py   # -> reports/paper-figures/twocol/tab_all_dsm.tex

Every entry is the test DSM loss. Rows: the neural kernel learned by EM, the global MLP, the window CNN, the transformer,
and the Bayes loss (exact score; synthetic data only, blank on real data). No linear row (the user, 5 Dec 2026).
Columns: two training-set sizes (few, many) per experiment, every model of a column on the same seeds, training and test
data (each experiment's own protocol):
  Laplace chain, Allen-Cahn field (Theta = 0.3)   E93, d = 32, n = 32 and 2048, medians over 8 seeds
  DNA hairpin                                      E98, d = 32, n = 16 and 256, medians over 8 seeds
Calcium imaging (E96) left the table on 8 Dec 2026 (the user: only approximately first order, said in the text; every n
in the appendix table, tab_real.py). The frames (E106) left the paper the same day. The lowest model of each column is
in bold. The table is narrow enough for one column (\footnotesize, 3.5 pt column separation).
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "core"))
import read_e98 as r98  # noqa: E402

OUT = ROOT / "reports" / "paper-figures" / "twocol"
MODELS = (("nk", "neural kernel"), ("mlp", "global MLP"), ("window", "window CNN"),
          ("transformer", "transformer"))
E93_ARM = {"nk": "kernel_em", "mlp": "mlp", "window": "window", "transformer": "transformer"}
E9X_ARM = {"nk": "energy", "mlp": "mlp", "window": "window", "transformer": "transformer"}
COLS = (("laplace", 32), ("laplace", 2048), ("field", 32), ("field", 2048), ("hairpin", 16), ("hairpin", 256))


def synthetic() -> dict:
    fs = [f for c in ("laplace", "field") for f in glob.glob(str(ROOT / "outputs" / f"hpc_E93_{c}_d32*" / "rows.csv"))]
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d = d[(d.d == 32) & (d.failed.fillna(0) == 0)]
    med = d.groupby(["dataset", "arm", "n"]).dsm.median()
    bayes = d.groupby(["dataset", "n"]).bayes.median()
    seeds = d.groupby(["dataset", "arm", "n"]).seed.nunique()
    out = {}
    for c, n in COLS[:4]:
        for m, _ in MODELS:
            assert seeds[(c, E93_ARM[m], n)] == 8, (c, m, n)
            out[(c, n, m)] = float(med[(c, E93_ARM[m], n)])
        out[(c, n, "bayes")] = float(bayes[(c, n)])
    return out


def hairpin() -> dict:
    k, n, _, _ = r98.load()
    t = r98.table(k, n)
    t = t[t.level == -1]
    med = t.groupby(["arm", "n_req"]).value.median()
    seeds = t.groupby(["arm", "n_req"]).seed.nunique()
    out = {}
    for _, s in COLS[4:6]:
        for m, arm in E9X_ARM.items():
            assert seeds[(arm, s)] == 8, (m, s)
            out[("hairpin", s, m)] = float(med[(arm, s)])
    return out


def table(vals: dict) -> str:
    lines = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{Laplace} & \multicolumn{2}{c}{Allen--Cahn} & \multicolumn{2}{c}{hairpin}\\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
             r"$n$ & " + " & ".join(f"{n:,}".replace(",", "{,}") for _, n in COLS) + r"\\", r"\midrule"]
    best = {col: min(vals[(*col, m)] for m, _ in MODELS) for col in COLS}
    for m, name in (*MODELS, ("bayes", "Bayes")):
        if m == "bayes":
            lines.append(r"\midrule")
        cells = []
        for col in COLS:
            v = vals.get((*col, m))
            s = "" if v is None else f"{v:.4f}"   # blank: the Bayes loss of real data is unknown
            cells.append(rf"\textbf{{{s}}}" if v is not None and m != "bayes" and v == best[col] else s)
        lines.append(f"{name} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    vals = {**synthetic(), **hairpin()}
    OUT.mkdir(parents=True, exist_ok=True)
    text = table(vals)
    (OUT / "tab_all_dsm.tex").write_text(text)
    print(f"== {OUT / 'tab_all_dsm.tex'}\n{text}")
    for col in COLS:   # for the src comment: the neural kernel against the best network of each column
        nets = {m: vals[(*col, m)] for m in ("mlp", "window", "transformer")}
        bm = min(nets, key=nets.get)
        print(f"{col}: neural kernel / best network ({bm}) = {vals[(*col, 'nk')] / nets[bm]:.3f}")


if __name__ == "__main__":
    main()
