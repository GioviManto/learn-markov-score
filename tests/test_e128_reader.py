"""Unit tests for read_e128's pieces that do not need E128's outputs (synthetic frames only)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools" / "core")]

import read_e128 as r  # noqa: E402


def test_wins_counts_nan_against():
    a = np.array([1.0, 1.0, np.nan, 1.0, 3.0, 1.0, 1.0, 1.0])
    b = np.array([2.0, np.nan, 2.0, 1.0, 2.0, 2.0, 2.0, 2.0])
    assert r.wins(a, b) == 4            # seeds 0, 5, 6, 7; 1-2 NaN, 3 tie, 4 loss


def test_full_median_needs_all_eight_seeds_but_keeps_inf():
    assert np.isnan(r.full_median([1.0] * 7))
    assert np.isnan(r.full_median([1.0] * 7 + [np.nan]))
    assert r.full_median([1, 2, 3, 4, 5, 6, np.inf, np.inf]) == 4.5


def test_dwell_nan_is_an_infinite_dwell_and_fails_a_finite_band():
    v = r.dwell_or_inf([10.0, np.nan])
    assert v[0] == 10.0 and np.isinf(v[1])
    assert not r.inside(np.inf, 5.0, 20.0)
    assert r.inside(10.0, 5.0, 20.0)
    assert not r.inside(10.0, np.nan, 20.0)            # no test dwell: the force fails


def test_p4_rule():
    assert r.p4_force_ok(0.90, 1.0, True)              # 10% below lmmse
    assert not r.p4_force_ok(0.96, 1.0, True)          # only 4%
    assert r.p4_force_ok(1.02, 1.0, False) and r.p4_force_ok(0.98, 1.0, False)
    assert not r.p4_force_ok(0.95, 1.0, False)
    assert not r.p4_force_ok(np.nan, 1.0, True)


def test_noisy_bins_match_the_histogram_of_their_own_samples():
    grid = np.linspace(-8, 8, 401)
    w = np.full(401, grid[1] - grid[0])
    log_pi = np.log(0.5 * np.exp(-0.5 * ((grid + 1) / 0.3) ** 2) + 0.5 * np.exp(-0.5 * ((grid - 1) / 0.3) ** 2))
    rng = np.random.default_rng(0)
    a = np.where(rng.random(200_000) < 0.5, -1.0, 1.0) + 0.3 * rng.standard_normal(200_000)
    y = a + 0.4 * rng.standard_normal(a.size)
    assert r.tv(r.noisy_bins(log_pi, grid, w, 0.4), r.hist_bins(y)) < 0.01


def test_log_slope_recovers_an_exponential_rate():
    F = np.array(r.TWO_STATE)
    assert abs(r.log_slope(F, 3.0 * np.exp(2.5 * F)) - 2.5) < 1e-9
    assert np.isnan(r.log_slope(F[:2], np.ones(2)))


def _frame(shift=0.0):
    rows = []
    for f in r.FORCES:
        for s in r.SEEDS:
            for n in r.SIZES:
                for a in r.ARMS:
                    rows.append(dict(force=f, seed=s, n_req=n, arm=a, metric="dsm", level=-1, failed=0,
                                     value=(0.5 if a == "energy" else 0.6) + shift))
            rows.append(dict(force=f, seed=s, n_req=-1, arm="lmmse", metric="dsm", level=-1, failed=0, value=0.7))
    return pd.DataFrame(rows)


def test_gates_g2_g3_on_a_complete_synthetic_frame():
    raw = _frame()
    t = r.pooled(raw, ("force", "seed", "n_req", "arm"))
    old = raw[(raw.force == r.G2_FORCE) & (raw.arm != "lmmse")].drop(columns="force")
    assert r.gate_g3(raw, t)[0]
    assert r.gate_g2(t, old)[0]
    bumped = old.assign(value=old.value * (1 + 1e-7))  # inside the nets' 1e-4, outside the kernel's 1e-9
    ok, msg = r.gate_g2(t, bumped)
    assert not ok and "round-off" in msg


def test_g3_fails_on_a_failed_cell():
    raw = _frame()
    i = raw.index[(raw.arm == "energy") & (raw.n_req == 934)][0]
    raw.loc[i, ["metric", "failed"]] = ["failed", 1]
    t = r.pooled(raw, ("force", "seed", "n_req", "arm"))
    ok, msg = r.gate_g3(raw, t)
    assert not ok and "FAILED cells 1" in msg


def test_g3_fails_on_any_failed_row_even_with_full_coverage():
    raw = _frame()
    extra = dict(force=12.35, seed=0, n_req=934, arm="energy", metric="failed", level=-1, failed=1, value=np.nan)
    raw = pd.concat([raw, pd.DataFrame([extra])], ignore_index=True)
    ok, msg = r.gate_g3(raw, r.pooled(raw, ("force", "seed", "n_req", "arm")))
    assert not ok and "fits 1536/1536" in msg
