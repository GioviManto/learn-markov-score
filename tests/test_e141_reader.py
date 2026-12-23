"""E141's reader on made-up tables: every gate and prediction must be able to pass and to fail."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_e139_reader import table as table139  # noqa: E402

import e139_kernel_choice as e139  # noqa: E402
import read_e141 as rd  # noqa: E402


@pytest.fixture(scope="module")
def ref():
    return table139()


def table(ref):
    h = ref[(ref.grid == "ref") & (ref.by == "dsm") & (ref.family == "energy16")].set_index(["dataset", "seed", "n"]).loss
    rows = []
    for d, s, n in e139.CELLS + e139.CALCIUM:
        rows.append(dict(dataset=d, seed=s, n=n, family="mixture1" if d == "gauss" else "energy16", points=101, half_width=6.0, seconds=60.0,
                         loss=0.4 * h[(d, s, n)] if d in rd.SYN else h[(d, s, n)], test_dsm_own=0.3, test_dsm_ref=0.3))
    return pd.DataFrame(rows)


def test_a_good_table_passes_everything(ref):
    v = rd.judge(table(ref), ref)
    v.pop("_tables")
    assert all(ok for ok, _ in v.values()), v


@pytest.mark.parametrize("key,change", [
    ("G1", lambda d: d.iloc[1:]),
    ("G1", lambda d: d.assign(loss=d.loss.where(d.index != 3, np.nan))),
    ("G2", lambda d: d.assign(test_dsm_own=0.302)),
    ("P1", lambda d: d.assign(loss=d.loss * np.where(d.dataset.isin(rd.SYN), 10, 1))),
    ("P2", lambda d: d.assign(loss=d.loss * np.where(d.dataset.isin(rd.SYN), 1, 1.02))),
    ("P3", lambda d: d.assign(loss=d.loss * np.where(d.dataset.isin(rd.SYN), 10, 1))),
    ("P4", lambda d: d.assign(family="mixture8")),
    ("P5", lambda d: d.assign(points=301)),
])
def test_each_can_fail(ref, key, change):
    assert not rd.judge(change(table(ref)), ref)[key][0]
