#!/usr/bin/env python
"""The DSM loss of E91's reruns, computed exactly as E89 computes every other fit (same per-level formula, same twelve
levels), so the paper can use the reruns in place of the 29 stalled E58 clean fits.

Checks, both required:
  C1  each rerun was scored on E58's test bundle: its per-level sq_ref equals the E58 row's of the same (cell, seed, n, t)
      to 1e-9 relative;
  C2  the pooled relative error recomputed from the per-level sums equals the stored risk_pooled to 1e-9 relative.

Writes outputs/E91_dsm/dsm.csv: one row per rerun, E89's columns, source "E58", arm "energy_h16", note "E91 rerun".

    python tools/core/e91_dsm.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e89_dsm_rescore as e89  # noqa: E402

OUT = ROOT / "outputs" / "E91_dsm"
KEY = ["cell", "seed", "n_chains"]


def main() -> int:
    r = pd.read_csv(ROOT / "outputs" / "hpc_E91_r0" / "kernels.csv")
    r = r[r.arm == "energy_h16"]
    lv = e89._per_level(r, "E58", cell_col="cell", note="E91 rerun")
    dsm = e89.dsm_table(lv)

    k58 = e89._cat("hpc_E58_kern_*/kernels.csv")
    k58 = k58[k58.arm == "energy_h16"].drop_duplicates(KEY + ["t"], keep="last").set_index(KEY + ["t"]).sq_ref
    own = r.drop_duplicates(KEY + ["t"], keep="last").set_index(KEY + ["t"]).sq_ref
    c1 = float(((own - k58.reindex(own.index)).abs() / k58.reindex(own.index)).max())
    stored = r.drop_duplicates(KEY).set_index(KEY).risk_pooled
    c2 = float(((dsm.set_index(KEY).risk - stored.reindex(dsm.set_index(KEY).index)).abs() / stored.reindex(
        dsm.set_index(KEY).index)).max())
    ok = np.isfinite(c1) and c1 <= 1e-9 and np.isfinite(c2) and c2 <= 1e-9 and len(dsm) == r.drop_duplicates(KEY).shape[0]
    print(f"C1 sq_ref vs E58's bundles: worst {c1:.1e}; C2 recomputed vs stored pooled error: worst {c2:.1e}; "
          f"{len(dsm)} fits, 12 levels each: {sorted(dsm.levels.unique())} -> {'pass' if ok else 'FAIL'}")
    if not ok:
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    dsm.to_csv(OUT / "dsm.csv", index=False)
    print(f"wrote {(OUT / 'dsm.csv').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
