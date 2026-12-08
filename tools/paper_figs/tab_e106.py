#!/usr/bin/env python
"""The E106 table of draft.tex (appendix app:video), from frozen outputs only.

    python tools/paper_figs/tab_e106.py   # -> reports/paper-figures/twocol/tab_video_dsm.tex

Also, since 8 Dec 2026, tab_alanine_dsm.tex (alanine(): alanine dipeptide only, every n). Compact form since 6 Dec 2026 (compact()): test DSM loss, seed medians, n = 16 and 1,024, clips of 32 and 96 frames.
Older form: rows per dataset, our kernel arms and the three networks. Entries: test DSM loss divided by the reference of the same
clip length (the exact score on synth, the best linear denoiser on the real data), seed median over 8 seeds, as
read_e106.py's D1. Columns: clips of 32 frames at n = 16 ... 4096 training clips, and clips of 96 frames (models trained
on 32 frames) at n = 16 and 1024. Loading, duplicate handling and the reference are read_e106.py's.
Also prints the numbers quoted in the text.
"""
from __future__ import annotations

import sys
from pathlib import Path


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


def dsm(t, ds, n, arm, L):
    return r.med([r.val(t, ds, s, n, arm, L) for s in r.SEEDS])


def lin(t, ds, L):
    v = t[(t.dataset == ds) & (t.arm == "lmmse") & (t.L == L) & (t.level == -1)].value
    return float(v.iloc[0])


KERNEL = {"synth": "ours", "alanine": "ours", "hairpin": "ours_noise", "colloid": "ours"}   # the hairpin: hidden chain
ROWNAME = {"synth": "synthetic 2-D chain", "alanine": "alanine dipeptide", "hairpin": "DNA hairpin",
           "colloid": "colloid"}
SHORT = (16, 1024)


def compact(t) -> str:
    """6 Dec 2026 (the user: no big tables, DSM loss, no ratios): test DSM loss, seed medians, at n = 16 and 1,024 for
    the kernel (on the hairpin the hidden-chain kernel of eq:measured), the U-Net and the two transformers, clips of 32
    and of 96 frames; last two columns the linear denoiser and, on the synthetic chain, the Bayes loss."""
    arms = [None] + list(r.NETS)
    lines = [r"\begin{tabular}{@{}lcccc@{\hskip 10pt}cccc@{\hskip 10pt}cc@{}}", r"\toprule",
             r" & \multicolumn{4}{c}{$n=16$} & \multicolumn{4}{c}{$n=1{,}024$} & & \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
             r" & kernel & U-Net & tr.\,rel. & tr.\,abs. & kernel & U-Net & tr.\,rel. & tr.\,abs. & linear & Bayes\\"]
    for L, title in ((r.D, "clips of 32 frames"), (r.DL, "clips of 96 frames")):
        lines += [r"\midrule", rf"\multicolumn{{11}}{{@{{}}l}}{{\emph{{{title}}}}}\\"]
        for ds in r.DATASETS:
            cells = []
            for n in SHORT:
                vals = [dsm(t, ds, n, KERNEL[ds] if a is None else a, L) for a in arms]
                lo = min(vals)
                cells += [rf"\textbf{{{v:.4f}}}" if v == lo else f"{v:.4f}" for v in vals]
            cells.append(f"{lin(t, ds, L):.4f}")
            cells.append(f"{r.ref(t, ds, L):.4f}" if ds == "synth" else "")
            lines.append(rf"\quad {ROWNAME[ds]} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def alanine(t) -> str:
    """8 Dec 2026 (the user: alanine only, back in the paper as a short Sec. 5 paragraph + an appendix table): test DSM
    loss of alanine dipeptide, seed medians over the same 8 seeds, at every n, for clips of 32 and of 96 frames (models
    trained on 32); the kernel, the two transformers and the U-Net; last row of each block the linear denoiser."""
    arms = ("ours", "tfm_rel", "tfm_abs", "unet")
    lines = [r"\begin{tabular}{@{}rcccc@{}}", r"\toprule",
             r"$n$ & kernel & tr.\,rel. & tr.\,abs. & U-Net\\"]
    for L, title in ((r.D, "clips of 32 frames"), (r.DL, "clips of 96 frames")):
        lines += [r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{title}}}}}\\"]
        for n in r.SIZES:
            vals = [dsm(t, "alanine", n, a, L) for a in arms]
            lo = min(vals)
            cells = [rf"\textbf{{{v:.4f}}}" if v == lo else f"{v:.4f}" for v in vals]
            lines.append(f"{n:,}".replace(",", "{,}") + " & " + " & ".join(cells) + r"\\")
        lines.append(rf"linear & \multicolumn{{4}}{{c}}{{{lin(t, 'alanine', L):.4f}}}\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    check, t = r.load()
    t = r.dsm_table(t)
    pool = r.pools(check)
    assert all(n <= pool[ds] for ds in r.DATASETS for n in SHORT)
    assert all(n <= pool["alanine"] for n in r.SIZES)
    text = compact(t)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tab_video_dsm.tex").write_text(text)
    print(f"== {OUT / 'tab_video_dsm.tex'}\n{text}")
    text = alanine(t)
    (OUT / "tab_alanine_dsm.tex").write_text(text)
    print(f"== {OUT / 'tab_alanine_dsm.tex'}\n{text}")
    for n in r.SIZES:   # seeds in which the kernel is below each network (clips of 32 / 96 frames)
        won = {a: [sum(r.val(t, "alanine", s, n, "ours", L) < r.val(t, "alanine", s, n, a, L) for s in r.SEEDS)
                   for L in (r.D, r.DL)] for a in r.NETS}
        print(f"alanine n={n}: kernel below in seeds (32, 96 frames): {won}")
    # numbers quoted in the text: change of each model's DSM loss from 32 to 96 frames (seed medians of the ratio)
    for ds in r.DATASETS:
        for a in (KERNEL[ds],) + r.NETS:
            ch = [r.med([r.val(t, ds, s, n, a, r.DL) / r.val(t, ds, s, n, a, r.D) for s in r.SEEDS]) for n in SHORT]
            print(f"{ds} {a}: DSM(96)/DSM(32) at n=16, 1024: " + ", ".join(f"{c:.3f}" for c in ch))
        print(f"{ds} linear DSM(96)/DSM(32): {lin(t, ds, r.DL) / lin(t, ds, r.D):.3f}")


if __name__ == "__main__":
    main()
