#!/usr/bin/env python
"""The E106 table of draft.tex (appendix app:video), from frozen outputs only.

    python tools/paper_figs/tab_e106.py   # -> reports/paper-figures/twocol/tab_video_dsm.tex

Rows: per dataset, our kernel arms and the three networks. Entries: test DSM loss divided by the reference of the same
clip length (the exact score on synth, the best linear denoiser on the real data), seed median over 8 seeds, as
read_e106.py's D1. Columns: clips of 32 frames at n = 16 ... 4096 training clips, and clips of 96 frames (models trained
on 32 frames) at n = 16 and 1024. Loading, duplicate handling and the reference are read_e106.py's.
Also prints the numbers quoted in the text.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "core"))
import read_e106 as r  # noqa: E402

OUT = ROOT / "reports" / "paper-figures" / "twocol"
COLS = [(r.D, 16), (r.D, 64), (r.D, 256), (r.D, 1024), (r.D, 4096), (r.DL, 16), (r.DL, 1024)]
NAMES = {"ours": "kernel", "ours_noise": "kernel + noise", "unet": "U-Net", "tfm_rel": "transformer, rel.",
         "tfm_abs": "transformer, abs."}
TITLES = {"synth": "synthetic 2-D chain (reference: exact score)", "alanine": "alanine dipeptide, 2-D (reference: best linear)",
          "hairpin": "DNA hairpin (reference: best linear)", "colloid": "colloid phase (reference: best linear)"}


def ratio(t, ds, n, arm, L):
    return r.med([r.val(t, ds, s, n, arm, L) / r.ref(t, ds, L) for s in r.SEEDS])


def main() -> None:
    check, t = r.load()
    t = r.dsm_table(t)
    pool = r.pools(check)
    lines = [r"\begin{tabular}{@{}lccccc@{\hskip 12pt}cc@{}}", r"\toprule",
             r" & \multicolumn{5}{c}{clips of 32 frames} & \multicolumn{2}{c}{clips of 96 frames}\\",
             r"\cmidrule(lr){2-6}\cmidrule(l{8pt}r){7-8}",
             r"$n$ & 16 & 64 & 256 & 1{,}024 & 4{,}096 & 16 & 1{,}024\\"]
    for ds in r.DATASETS:
        lines += [r"\midrule", rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{TITLES[ds]}}}}}\\"]
        for arm in r.arms_of(ds) + r.NETS:
            cells = []
            for L, n in COLS:
                v = ratio(t, ds, n, arm, L) if n <= pool[ds] else float("nan")
                cells.append(f"{v:.3f}" if np.isfinite(v) else "--")
            lines.append(rf"\quad {NAMES[arm]} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tab_video_dsm.tex").write_text(text)
    print(f"== {OUT / 'tab_video_dsm.tex'}\n{text}")
    # numbers quoted in the text
    params = t.dropna(subset=["n_params"]).groupby(["dataset", "arm"]).n_params.first() if "n_params" in t else None
    if params is not None:
        print("parameters:", params.to_dict())
    for ds in r.DATASETS:
        best_ours = {n: min(ratio(t, ds, n, a, r.D) for a in r.arms_of(ds)) for n in r.sizes_of(ds, pool)}
        best_net = {n: min(ratio(t, ds, n, a, r.D) for a in r.NETS) for n in r.sizes_of(ds, pool)}
        print(f"{ds}: best kernel arm vs best network (medians, d=32): "
              + ", ".join(f"n{n} {best_ours[n]:.3f}/{best_net[n]:.3f}" for n in best_ours))


if __name__ == "__main__":
    main()
