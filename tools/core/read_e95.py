#!/usr/bin/env python
"""Read E95 (the Allen-Cahn table in one protocol and in the DSM loss) against experiments/registry/E95.json.

    python tools/core/read_e95.py

Written 24 Nov 2026 after the outputs were fetched, merged and frozen, and BEFORE any E95 number was read (the fetch
printed only coverage: 8 seeds x 11 arms per cell, no failed row). Conventions fixed here:
  * seed medians over the seeds present; "below" is strict; a missing or failed row of an arm a prediction needs counts
    against it (the arm's median for that cell is then NaN and the comparison fails);
  * P1  site_energy has the lowest median excess of ALL arms of the cell (kernels, networks and lmmse), at every cell;
  * P2  each of site_energy, neural_kernel, tilted_spline, free_mixture, loglinear, mdn is below each of mlp, window,
        transformer, at every cell;
  * P3  median excess of shift_mixture >= 0.9 x that of lmmse, at every cell;
  * P4  neural_kernel below window in >= 7 of 8 seeds (paired by seed), at every cell.
D1: median excess of every arm per cell, and the Bayes loss per cell. D2: the same divided by the lmmse median (the form
of the earlier table).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CELLS = ("T0.3_h1_L32", "T0.5_iso_L32", "T1_iso_L32", "T2_iso_L32")
SHAPE_KERNELS = ("site_energy", "neural_kernel", "tilted_spline", "free_mixture", "loglinear", "mdn")
NETS = ("mlp", "window", "transformer")
ORDER = ("site_energy", "neural_kernel", "tilted_spline", "free_mixture", "loglinear", "mdn", "shift_mixture",
         "transformer", "window", "mlp", "lmmse")


def load() -> pd.DataFrame:
    d = pd.concat([pd.read_csv(ROOT / "outputs" / f"hpc_E95_{c}" / "rows.csv") for c in CELLS], ignore_index=True)
    d["failed"] = d["failed"].fillna(0).astype(int)
    return d


def main() -> int:
    d = load()
    ok = d[d.failed == 0]
    print(f"coverage: {len(d)} rows, failed {int(d.failed.sum())}; per cell: "
          + ", ".join(f"{c} {len(d[d.cell == c])}" for c in CELLS))
    med = ok.groupby(["cell", "arm"]).excess.median().unstack("cell").reindex(index=list(ORDER), columns=list(CELLS))
    bayes = ok.groupby("cell").bayes.median().reindex(list(CELLS))
    res = {}
    res["P1"] = all(np.isfinite(med[c]).all() and med[c].idxmin() == "site_energy" for c in CELLS)
    res["P2"] = all(med.loc[k, c] < med.loc[n, c] for c in CELLS for k in SHAPE_KERNELS for n in NETS)
    res["P3"] = all(med.loc["shift_mixture", c] >= 0.9 * med.loc["lmmse", c] for c in CELLS)
    p4 = {}
    for c in CELLS:
        x = ok[ok.cell == c].pivot_table(index="seed", columns="arm", values="excess")
        both = x[["neural_kernel", "window"]].dropna()
        p4[c] = int((both.neural_kernel < both.window).sum())
    res["P4"] = all(v >= 7 for v in p4.values())
    print("\nP1 lowest arm per cell: " + ", ".join(f"{c}: {med[c].idxmin()}" for c in CELLS))
    print("P2 worst case (largest kernel median / smallest network median) per cell: " + ", ".join(
        f"{c}: {max(med.loc[k, c] for k in SHAPE_KERNELS) / min(med.loc[n, c] for n in NETS):.3f}" for c in CELLS))
    print("P3 shift_mixture / lmmse per cell: " + ", ".join(f"{c}: {med.loc['shift_mixture', c] / med.loc['lmmse', c]:.3f}" for c in CELLS))
    print("P4 neural_kernel below window, seeds of 8: " + ", ".join(f"{c}: {v}" for c, v in p4.items()))
    print({p: ("CONFIRMED" if v else "FALSIFIED") for p, v in res.items()})
    with pd.option_context("display.width", 200):
        print("\nD1 median excess DSM loss (rows: arm; columns: cell)")
        print(med.to_string(float_format=lambda v: f"{v:.3e}"))
        print("Bayes loss (median over seeds): " + ", ".join(f"{c} {bayes[c]:.4f}" for c in CELLS))
        print("\nD2 the same divided by the best linear denoiser (lmmse)")
        print((med / med.loc["lmmse"]).to_string(float_format=lambda v: f"{v:.3f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
