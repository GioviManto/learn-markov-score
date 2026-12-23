"""E139's reader on made-up tables: every gate and prediction must be able to pass and to fail."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools" / "core"), str(ROOT / "experiments"), str(ROOT / "packages" / "gridbp" / "src")]
import e139_kernel_choice as e139  # noqa: E402
import read_e139 as rd  # noqa: E402

BEST = {"gauss": "mixture1", "laplace": "mixture8", "field_T0.3": "energy32", "field_T1": "tilt4x16"}


def table():
    rows = []
    for plan in ("main", "grid"):
        for fam, grid, cells in e139.plan(plan):
            for d, s, n in cells:
                syn = d in rd.SYN
                f = 2.5 if (d, fam) == ("gauss", "energy16") else 1.0 if fam == BEST.get(d, "energy16") else (1.02 if fam == "tilt4x16" else 1.5 + 0.01 * len(fam))
                loss = f * 0.01 * (32 / n) ** 0.5 if syn else 0.25 * (1 + 0.001 * f)
                for by in ("dsm", "ev"):
                    rows.append(dict(dataset=d, seed=s, n=n, family=fam, grid=grid, by=by, excess=loss if syn else np.nan, test_dsm=0.3 + loss if syn else loss,
                                     bayes_dsm=0.3 if syn else None, val_dsm=loss, val_ev=-loss, loss=loss))
    return pd.DataFrame(rows)


def ref(df):
    d = df[(df.family == "energy16") & (df.grid == "ref") & (df.by == "dsm") & ~df.dataset.isin(rd.SYN)]
    return pd.DataFrame(dict(ds=d.dataset, seed=d.seed, n_req=d.n, value=d.test_dsm))


@pytest.fixture(scope="module")
def good():
    return table()


def test_all_pass_on_a_table_built_to_pass(good):
    r = rd.judge(good, ref(good))
    assert {k for k, v in r.items() if k != "_tables" and not v[0]} == set()


@pytest.mark.parametrize("key, edit", [
    ("G1", lambda d: d.assign(test_dsm=np.where(d.dataset == "hairpin", d.test_dsm * 1.01, d.test_dsm))),
    ("G2", lambda d: d.iloc[2:]),
    ("G3", lambda d: d.assign(test_dsm=np.where(d.dataset == "gauss", 0.29, d.test_dsm))),
    ("P1", lambda d: d.assign(val_dsm=np.where(d.family == "mdn2", -1.0, d.val_dsm), loss=np.where(d.family == "mdn2", 9.0, d.loss))),
    ("P2", lambda d: d.assign(loss=np.where(d.family == "energy16", 0.0, d.loss))),
    ("P3", lambda d: d.assign(val_ev=np.where(d.family == "mdn2", 1.0, d.val_ev), loss=np.where(d.family == "mdn2", 9.0, d.loss))),
    ("P4", lambda d: d.assign(loss=np.where((d.family == "energy16") & (d.dataset == "gauss"), 0.011, d.loss))),
    ("P5", lambda d: d.assign(loss=np.where(d.grid == "u101", d.loss * 1.2, d.loss))),
    ("P6", lambda d: d[~((d.grid == "auto") & (d.dataset == "laplace"))]),
    ("P7", lambda d: d.assign(loss=np.where(d.family == "tilt4x16", d.loss * 2, d.loss))),
])
def test_each_line_can_fail(good, key, edit):
    base = ref(good)
    assert not rd.judge(edit(good.copy()), base)[key][0]


def test_loading_the_stacks(tmp_path):
    """The columns that only the files have: `stack` is also the name of a pandas method."""
    import json
    (tmp_path / "stacks").mkdir()
    row = dict(dataset="gauss", seed=0, n=32, family="mixture1", grid="ref", by="dsm", excess=0.01, test_dsm=0.3, stack=4, stack_seconds=96.0)
    (tmp_path / "stacks" / "a.json").write_text(json.dumps(dict(rows=[row, {**row, "dataset": "hairpin", "excess": None}])))
    df = rd.load(tmp_path)
    np.testing.assert_allclose(df.ms, 10.0)
    np.testing.assert_allclose(df.loss.astype(float), [0.01, 0.3])
