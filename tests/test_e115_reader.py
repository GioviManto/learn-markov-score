"""E115's reader: validation-curve parsing, the choice of C, and seed-paired counting."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "core"))
import read_e115 as r  # noqa: E402


def test_val_best_takes_the_lowest_finite_value():
    assert r.val_best("10:0.5;20:0.3;40:inf;60:0.4") == 0.3
    assert r.val_best("") == np.inf
    assert r.val_best(np.nan) == np.inf


def test_choose_lowest_val_and_ties_go_to_smaller_c():
    cells = pd.DataFrame(dict(seed=[0, 0, 0, 1, 1], n=[16] * 5, arm=["mdn1", "mdn4", "mdn8", "mdn2", "mdn8"],
                              components=[1, 4, 8, 2, 8], val=[0.5, 0.3, 0.3, 0.2, 0.1], test=[1, 2, 3, 4, 5]))
    ch = r.choose(cells).set_index("seed")
    assert ch.loc[0, "components"] == 4          # tie between 4 and 8 -> 4
    assert ch.loc[1, "components"] == 8


def test_choose_ignores_non_mdn_and_infinite_val():
    cells = pd.DataFrame(dict(seed=[0, 0, 0], n=[16] * 3, arm=["free4", "mdn2", "mdn4"], components=[-1, 2, 4],
                              val=[0.0, np.inf, 0.4], test=[1, 2, 3]))
    ch = r.choose(cells)
    assert list(ch.arm) == ["mdn4"]


def test_real_cells_drops_failed_and_reads_level_minus_one():
    d = pd.DataFrame(dict(seed=[0, 0, 0], n_req=[16] * 3, arm=["mdn2", "mdn2", "mdn4"], components=[2, 2, 4],
                          metric=["dsm", "dsm", "failed"], level=[0.1, -1, -1], value=[9.0, 0.25, np.nan],
                          failed=[0, 0, 1], val_curve=["10:0.3", "10:0.3", ""]))
    c = r.real_cells(d)
    assert list(c.arm) == ["mdn2"] and c.test.iloc[0] == 0.25 and c.val.iloc[0] == 0.3


def test_paired_below_counts_missing_against():
    a = pd.Series({0: 0.1, 1: 0.5, 2: 0.1})
    b = pd.Series({0: 0.2, 1: 0.4})
    assert r.paired_below(a, b, seeds=(0, 1, 2, 3)) == 1
