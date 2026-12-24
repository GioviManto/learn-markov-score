"""E144's reader on made-up tables: every gate and prediction must be able to pass and to fail; its ten problems are the ones registered."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "tools/core"), str(ROOT / "packages/gridbp/src")]
import e143_criteria as e143  # noqa: E402
import read_e143 as r143  # noqa: E402
import read_e144 as rd  # noqa: E402


def table(problems, loss, width):
    return pd.DataFrame([dict(dataset=d, seed=s, n=n, criterion=c, family="energy16", points=401, half_width=width, settled=True, loss=loss)
                         for d, s, n in problems for c in r143.CRITERIA])


NEW, OLD = table(e143.UNCOVERED, 0.2, 14.0), table(e143.PROBLEMS, 0.21, 8.0)
REF = pd.DataFrame([dict(dataset=d, seed=s, n=n, family="energy16", by="dsm", loss=0.2) for d, s, n in e143.PROBLEMS])
OUT = (NEW.dataset == "calcium7") & (NEW.seed == 7) & (NEW.n == 128)


def test_a_good_table_passes_everything():
    v = rd.judge(NEW, OLD, REF)
    assert len(v.pop("_table")) == 30 and all(ok for ok, _ in v.values()), v


@pytest.mark.parametrize("key,change", [
    ("G1", lambda d: d.iloc[1:]),
    ("G1", lambda d: d.assign(loss=d.loss.where(d.index != 3))),
    ("G2", lambda d: d.assign(half_width=8.0)),
    ("P1", lambda d: d.assign(loss=d.loss.where(~OUT, 0.23))),
    ("P1", lambda d: d[~OUT]),
    ("P2", lambda d: d.assign(loss=d.loss.where(d.criterion != "evidence", 0.207))),
    ("P2", lambda d: d.assign(loss=d.loss.where(d.criterion != "denoising", 0.209))),
    ("P3", lambda d: d.assign(loss=d.loss.where(d.seed != 4, 0.22))),
])
def test_each_can_fail(key, change):
    assert not rd.judge(change(NEW), OLD, REF)[key][0]


def test_the_ten_problems_are_registered_and_a_subset_of_e143():
    design = json.loads((ROOT / "experiments/registry/E144.json").read_text())["design"]
    assert set(e143.UNCOVERED) <= set(e143.PROBLEMS) and len(set(e143.UNCOVERED)) == rd.N_PROBLEMS and rd.OUTLIER in e143.UNCOVERED
    assert all(f"{d} seed {s} n {n}" in design for d, s, n in e143.UNCOVERED)
