"""E143's reader on made-up tables: every gate and prediction must be able to pass and to fail; and the script's own files load."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "tools/core"), str(ROOT / "packages/gridbp/src")]
import e139_kernel_choice as e139  # noqa: E402
import read_e143 as rd  # noqa: E402


@pytest.fixture(scope="module")
def ref():
    rows = [dict(dataset=d, seed=s, n=n, family=f, by=by, grid="ref", loss=0.3 + 0.001 * i, val_dsm=0.3 + 0.001 * i, val_ev=-0.3 - 0.001 * i)
            for d, s, n in e139.FRESH for i, f in enumerate(("energy16", *[x for x in e139.FRESH_FAMILIES if x != "energy16"])) for by in ("dsm", "ev")]
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def table():
    return pd.DataFrame([dict(dataset=d, seed=s, n=n, criterion=c, family="energy16", points=101, half_width=6.0, em_steps=80, settled=True, loss=0.29,
                              test_dsm_own=0.3, test_dsm_ref=0.3, seconds=60.0) for d, s, n in e139.FRESH for c in rd.CRITERIA])


def test_a_good_table_passes_everything(table, ref):
    v = rd.judge(table, ref)
    assert len(v.pop("_tables")) == 3 and all(ok for ok, _ in v.values()), v


def scaled(d, criterion, real, factor):
    on = (d.criterion == criterion) & (d.dataset.isin(rd.SYN) != real)
    return d.assign(loss=d.loss * np.where(on, factor, 1.0))


@pytest.mark.parametrize("key,change", [
    ("G1", lambda d: d.iloc[1:]),
    ("G1", lambda d: d.assign(loss=d.loss.where(d.index != 3, np.nan))),
    ("G2", lambda d: d.assign(test_dsm_own=0.302)),
    ("P1", lambda d: scaled(d, "denoising", False, 1.1)),
    ("P2", lambda d: scaled(d, "denoising", True, 1.1)),
    ("P3", lambda d: scaled(d, "evidence", True, 1.1)),
    ("P4", lambda d: scaled(d, "evidence", False, 1.2)),
    ("P4", lambda d: scaled(d, "evidence", False, 0.8)),
    ("P5", lambda d: d.assign(settled=d.dataset.isin(rd.SYN))),
    ("P6", lambda d: scaled(d, "denoising", False, 1.7)),
])
def test_each_can_fail(table, ref, key, change):
    assert not rd.judge(change(table), ref)[key][0]


def test_missing_stacks_fail_the_gate(table, ref):
    assert not rd.judge(table, ref.iloc[2:])["G1"][0]


def test_it_loads_what_the_script_writes(tmp_path):
    (tmp_path / "problems").mkdir()
    row = dict(dataset="hairpin", seed=8, n=16, criterion="evidence", family="energy16", excess_own=float("nan"), test_dsm_own=0.25, settled=True)
    (tmp_path / "problems" / "hairpin_s8_n16.json").write_text(json.dumps(dict(rows=[row, dict(row, criterion="denoising")], seconds=3.0)))
    d = rd.load(tmp_path)
    assert len(d) == 2 and (d.loss == 0.25).all() and (d.seconds == 3.0).all()
