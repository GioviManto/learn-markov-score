"""Unit tests for read_e135 / read_e136 decision rules (no E135/E136 output needed)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools" / "core")]

import read_e135 as r5  # noqa: E402
import read_e136 as r6  # noqa: E402


def test_e135_rules_count_missing_against():
    assert np.isnan(r5.full_median([1.0] * 7)) and r5.full_median(np.arange(8.0)) == 3.5
    assert r5.strictly_increasing([1, 2, 3, 4]) and not r5.strictly_increasing([1, 2, 2, 4])
    assert not r5.strictly_increasing([1, np.nan, 3, 4])
    assert r5.spread_ok([1.0, 1.02, 1.03]) and not r5.spread_ok([1.0, 1.04]) and not r5.spread_ok([1.0, np.nan])


def test_e136_rules():
    k = np.full(8, 0.06)
    assert r6.wins_half(np.full(8, 0.03), k, 0.5) == 8
    assert r6.wins_half(np.r_[np.full(7, 0.03), np.nan], k, 0.5) == 7
    assert r6.wins_half(np.full(8, 0.0301), k, 0.5) == 0
    c = r6.exact_acf(0.5, 8)
    assert c[0] == 1 and np.allclose(c[1:], 0)
    assert abs(r6.exact_acf(0.8, 8)[8] - 0.209) < 1e-3
