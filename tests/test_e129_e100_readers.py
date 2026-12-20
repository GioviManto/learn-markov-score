"""Unit checks of the E129 and E100 readers' pure parts, on synthetic inputs (no E129/E100 output is read):
the exact fGn correlation, the distance, the 'missing counts against' rule of P2/P4 and R1, and the hybrid gate's
tolerance."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "core"))
import read_e100 as r100
import read_e129 as r129


def test_exact_fgn_correlation():
    assert np.allclose(r129.exact_acf(0.5, 8)[1:], 0.0)                    # white noise
    assert abs(r129.exact_acf(0.6, 8)[8] - 0.023) < 5e-4                   # the registry's 0.023 (0.0228)
    assert abs(r100.exact_acf(0.7, 8)[8] - 0.081) < 5e-4 and abs(r100.exact_acf(0.8, 8)[8] - 0.209) < 5e-4
    c = r129.exact_acf(0.75, 64)
    assert c[0] == 1.0 and np.all(np.diff(c[1:]) < 0)                      # positive, decreasing for H > 1/2


def test_distance():
    ref = np.zeros(65)
    c = np.full(65, 0.1)
    assert abs(r129.dist(c, ref, range(1, 17)) - 0.1) < 1e-12
    assert np.isnan(r129.dist(c[:10], ref, range(1, 17)))                 # too short: NaN, not a silent pass


def _G(H, d_better_seeds):
    """Arms D and A at one H: D has the exact correlation in the given seeds, A in the others."""
    ex = r129.exact_acf(H, 64)
    G = {}
    for s in r129.SEEDS_FGN:
        good, bad = ex.copy(), ex.copy()
        bad[1:] += 0.05
        G[("fgn", H, s, "D")] = good if s in d_better_seeds else bad
        G[("fgn", H, s, "A")] = bad if s in d_better_seeds else good
    return G


def test_closer_counts_and_missing_rule():
    G = _G(0.6, {0, 1, 2})
    assert r129.d_closer_fgn(G, 0.6) == 3
    del G[("fgn", 0.6, 7, "D")]                                            # a missing D cell
    assert r129.d_closer_fgn(G, 0.6) == 4                                  # counts AGAINST 'D is not closer'
    assert r129.d_closer_fgn(G, 0.6, missing_counts_as_closer=False) == 3  # R1 never finds on a missing cell


def test_hybrid_gate_tolerance():
    idx = pd.MultiIndex.from_tuples([("fgn", 0.6, 0, 512, "base"), ("fgn", 0.6, 0, 512, "hybrid_bigru")],
                                    names=["family", "key", "seed", "n", "arm"])
    d = pd.DataFrame({"test": [1.0, 0.9], "test_ckpt0": [np.nan, 1.0 + 5e-7]}, index=idx)
    assert r100.rel(r100.val(d, "fgn", 0.6, 0, 512, "hybrid_bigru", "test_ckpt0"), r100.val(d, "fgn", 0.6, 0, 512, "base")) <= 1e-6
    d.loc[("fgn", 0.6, 0, 512, "hybrid_bigru"), "test_ckpt0"] = 1.0 + 5e-6
    assert r100.rel(r100.val(d, "fgn", 0.6, 0, 512, "hybrid_bigru", "test_ckpt0"), r100.val(d, "fgn", 0.6, 0, 512, "base")) > 1e-6
    assert not r100.lt(np.nan, 1.0) and not r100.lt(1.0, np.nan)          # a NaN side counts against
