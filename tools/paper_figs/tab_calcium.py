#!/usr/bin/env python
"""The two calcium-imaging tables of draft-updated, from frozen outputs only.

    python tools/core/e84_dsm.py              # first: E84 in the DSM loss (outputs/E84_dsm/dsm.csv)
    python tools/paper_figs/tab_calcium.py    # -> reports/paper-figures/twocol/tab_calcium_{synth,real}.tex

tab_calcium_synth: E84 (synthetic calcium chains, exact score known): excess DSM loss x 1e3, medians over 8 seeds, for
n = 128, 512, 2048 on both chains, with the Bayes loss of each chain.
tab_calcium_real: E88 (Spikefinder, amendment-2 outputs): per dataset, the test DSM loss at n = 2048 (seed means over
the two neuron splits; a dash where the fit failed) and the median spike correlation over the test neurons of both
splits (kernels at n = 2048).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "paper-figures" / "twocol"


def _num(v: float) -> str:
    return f"{v:.3g}" if v >= 0.01 else f"{v:.2g}"


def synth() -> str:
    d = pd.read_csv(ROOT / "outputs" / "E84_dsm" / "dsm.csv")
    med = d.groupby(["arm", "cell", "n_chains"]).excess.median()
    bayes = d.groupby("cell").bayes.median()
    cols = [(c, n) for c in ("calcium_a", "calcium_b") for n in (128, 512, 2048)]
    rows = (("mixture", "mixture (EM)"), ("free4", "free mixture (EM)"), ("energy", "neural kernel (EM)"),
            ("energy_clean", "neural kernel (clean)"), None, ("window", "window CNN"), ("mlp", "global MLP"), None,
            ("lmmse", "best linear"))
    lines = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{chain A} & \multicolumn{3}{c}{chain B}\\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"$n$ & 128 & 512 & 2{,}048 & 128 & 512 & 2{,}048\\", r"\midrule"]
    for r in rows:
        if r is None:
            lines.append(r"\midrule"); continue
        arm, name = r
        lines.append(f"{name} & " + " & ".join(_num(1e3 * med[(arm, c, n)]) for c, n in cols) + r"\\")
    lines += [r"\midrule", r"Bayes loss & \multicolumn{3}{c}{" + f"{bayes['calcium_a']:.3f}" + r"} & \multicolumn{3}{c}{"
              + f"{bayes['calcium_b']:.3f}" + r"}\\", r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def real() -> str:
    o = ROOT / "outputs"
    k = pd.concat([pd.read_csv(o / f"hpc_E88_kern_{p}2" / "kernels.csv") for p in ("a", "b")], ignore_index=True)
    k["failed"] = k["failed"].fillna(0).astype(int)
    n = pd.read_csv(o / "hpc_E88_nets2" / "nets.csv")
    b = pd.read_csv(o / "hpc_E88_base2" / "baselines.csv")
    fit = pd.concat([k[(k.metric == "dsm") & (k.level == -1) & (k.failed == 0)], n[(n.metric == "dsm") & (n.level == -1)]],
                    ignore_index=True)
    fit = fit[fit.n_req == 2048]
    dsm = fit.groupby(["dataset", "arm"]).value.agg(["mean", "count"])
    sp = k[(k.metric == "spike_corr") & (k.n_req == 2048)][["dataset", "seed", "neuron", "arm", "value"]]
    sp = pd.concat([sp, b[["dataset", "seed", "neuron", "arm", "value"]]], ignore_index=True)
    spm = sp.groupby(["dataset", "arm"]).value.median()
    dsm_arms = ("gauss", "mixture", "energy", "window", "bigru")
    sp_arms = ("energy", "gauss", "raw", "oasis")
    lines = [r"\begin{tabular}{@{}lccccc@{\hskip 14pt}cccc@{}}", r"\toprule",
             r" & \multicolumn{5}{c}{test DSM loss, $n=2{,}048$} & \multicolumn{4}{c}{spike correlation}\\",
             r"\cmidrule(lr){2-6}\cmidrule(l{8pt}r){7-10}",
             r"dataset & Gaussian & mixture & neural & window & BiGRU & neural & Gaussian & raw & OASIS\\",
             r" & chain & & kernel & CNN & & kernel & chain & & \\", r"\midrule"]
    for ds in range(1, 11):
        cells = []
        for a in dsm_arms:
            ok = (ds, a) in dsm.index and int(dsm.loc[(ds, a), "count"]) == 2
            cells.append(f"{dsm.loc[(ds, a), 'mean']:.4f}" if ok else "--")
        for a in sp_arms:
            v = spm.get((ds, a), np.nan)
            cells.append(f"{v:.2f}" if np.isfinite(v) else "--")
        lines.append(f"{ds} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in (("tab_calcium_synth.tex", synth()), ("tab_calcium_real.tex", real())):
        (OUT / name).write_text(text)
        print(f"== {OUT / name}\n{text}")


if __name__ == "__main__":
    main()
