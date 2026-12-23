"""E142's reader on a made-up table, and its second-order chains against their moments."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools" / "core"), str(ROOT / "experiments"), str(ROOT / "packages" / "gridbp" / "src")]
import e142_order as e142  # noqa: E402
import read_e142 as rd  # noqa: E402


def table():
    rows = []
    for d, s, n in e142.PROBLEMS:
        two = d in rd.SECOND
        called = 2 if two and (n >= 128 or s < 4) else 1
        rows.append(dict(dataset=d, seed=s, n=n, order=called, points=70, seconds=60.0, gain_per_site=0.01 if two else 0.0, se=0.002, dsm_true=None if d == "hairpin" else 0.28,
                         dsm_first=0.29, dsm_second=0.285 if two else 0.2901, excess_first=0.01, excess_second=0.003 if two else 0.0101))
    return pd.DataFrame(rows)


def test_a_good_table_passes():
    v = rd.judge(table())
    v.pop("_tables")
    assert all(ok for ok, _ in v.values()), v


@pytest.mark.parametrize("key,change", [
    ("G1", lambda d: d.iloc[1:]),
    ("G1", lambda d: d.assign(dsm_second=d.dsm_second.where(d.index != 0, np.nan))),
    ("G2", lambda d: d.assign(dsm_first=0.2)),
    ("P1", lambda d: d.assign(order=2)),
    ("P2", lambda d: d.assign(order=1)),
    ("P3", lambda d: d.assign(order=2)),
    ("P4", lambda d: d.assign(excess_second=0.009)),
    ("P5", lambda d: d.assign(dsm_second=0.3)),
    ("P6", lambda d: d.assign(order=2)),
])
def test_each_can_fail(key, change):
    assert not rd.judge(change(table()))[key][0]


@pytest.mark.parametrize("kind", rd.SECOND)
def test_the_second_order_chains_are_stationary_with_the_intended_correlations(kind):
    x = e142.draw(np.random.default_rng(0), kind, 100000, 12)
    assert np.abs(x.var(0) - 1).max() < 0.03
    assert abs(np.mean(x[:, -1] * x[:, -2]) - e142.R1) < 0.02 and abs(np.mean(x[:, -1] * x[:, -3]) - (e142.A1 * e142.R1 + e142.A2)) < 0.02
