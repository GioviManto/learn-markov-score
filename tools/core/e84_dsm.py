#!/usr/bin/env python
"""The DSM loss of E84's fits (synthetic calcium imaging; frozen 19 and 24 Nov 2026, read 24 Nov with read_e84.py in the
relative score error), by E89's formula from the stored per-level sums: excess = mean_t Delta_t sq_err / M, Bayes loss
= mean_t (1 - Delta_t sq_ref / M). Every E84 row (kernels by EM, the clean-data kernel, the Gaussian closure and the
networks) stores the twelve per-level sums, so nothing is rescored.

Check C3 (required, as in e86_dsm.py): every fit has twelve levels and its recomputed pooled relative error equals the
stored one to 1e-9.

Writes outputs/E84_dsm/dsm.csv (E89's columns, source "E84", cell = chain).

    python tools/core/e84_dsm.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e89_dsm_rescore as e89  # noqa: E402

OUT = ROOT / "outputs" / "E84_dsm"


def main() -> int:
    k = pd.concat([pd.read_csv(p) for p in sorted((ROOT / "outputs").glob("hpc_E84_kern_*/kernels.csv"))], ignore_index=True)
    n = pd.read_csv(ROOT / "outputs" / "hpc_E84_nets" / "nets.csv")
    rows = pd.concat([k, n], ignore_index=True)
    rows = rows[rows.failed.fillna(0) == 0]
    levels = e89._per_level(rows, "E84", cell_col="chain")
    dsm = e89.dsm_table(levels)
    key = ["cell", "arm", "seed", "n_chains"]
    stored = rows.rename(columns={"chain": "cell"}).drop_duplicates(key).set_index(key).risk_pooled
    got = dsm.set_index(key).risk
    c3 = float(((got - stored.reindex(got.index)).abs() / stored.reindex(got.index)).max())
    ok = bool((dsm.levels == 12).all()) and c3 <= 1e-9 and len(dsm) == len(stored)
    print(f"C3 {len(dsm)} fits: levels {sorted(dsm.levels.unique())}, worst |pooled recomputed - stored| / stored {c3:.1e} "
          f"-> {'pass' if ok else 'FAIL'}")
    if not ok:
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    dsm.to_csv(OUT / "dsm.csv", index=False)
    print(f"wrote {(OUT / 'dsm.csv').relative_to(ROOT)}: {dsm.groupby(['cell', 'arm']).size().to_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
