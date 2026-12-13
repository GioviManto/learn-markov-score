"""The E117 reader on synthetic rows: onset, and P1-P7 confirmed or falsified as worded (registry E117.json)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "core"))
import read_e117 as r  # noqa: E402

LADDER = (500, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000)


def _rows(onset_small=4000, kernel_gap=0.002, f_last=0.3, f_sel=0.0, kl_sel=0.5, kl_last=2.0):
    rows = []
    for ds in r.DATASETS:
        sizes = r.SIZES[ds]
        for i, n in enumerate(sizes):
            onset = None if n == max(sizes) else onset_small * 2 ** i     # never at the largest n
            for s in r.SEEDS:
                for arm in r.ARMS:
                    for st in LADDER:
                        if arm == "kernel":
                            g = kernel_gap
                        else:
                            g = 0.2 if onset is not None and st >= onset else 0.01
                        rows.append(dict(dataset=ds, n=n, seed=s, arm=arm, kind="curve", step=st, rel_gap=g,
                                         train_dsm=1 - g, test_dsm=1.0, val=1.0, failed=0))
                    rows.append(dict(dataset=ds, n=n, seed=s, arm=arm, kind="fit", selected=1000, last=128000,
                                     source_test_dsm=1.0, failed=0))
                    small = n == min(sizes) and arm != "kernel"
                    rows.append(dict(dataset=ds, n=n, seed=s, arm=arm, kind="mem", which="selected", step=1000,
                                     f_mem=f_sel, nn_kl=kl_sel, med_ratio=1.0, failed=0))
                    rows.append(dict(dataset=ds, n=n, seed=s, arm=arm, kind="mem", which="last", step=128000,
                                     f_mem=f_last if small else 0.0, nn_kl=kl_last if small else kl_sel,
                                     med_ratio=1.0, failed=0))
    return pd.DataFrame(rows)


def test_onset_first_checkpoint_above_five_percent_and_never():
    d = _rows()
    assert r.onset(d, "laplace", 32, 0, "mlp") == 4000
    assert r.onset(d, "laplace", 2048, 0, "mlp") == np.inf
    assert np.isnan(r.onset(d, "laplace", 99, 0, "mlp"))


def test_all_predictions_confirmed_on_the_predicted_pattern():
    d = _rows()
    for fn in (r.p1, r.p2, r.p3, r.p4, r.p5, r.p6, r.p7):
        ok, msg = fn(d)
        assert ok, (fn.__name__, msg)


def test_each_prediction_falsified_by_its_counter_pattern():
    assert not r.p1(_rows(onset_small=10 ** 9))[0]              # no overfit at 128,000
    assert not r.p3(_rows(kernel_gap=0.02))[0]                  # kernel gap above 1%
    assert not r.p5(_rows(f_sel=0.05))[0]
    assert not r.p6(_rows(f_last=0.05))[0]
    assert not r.p7(_rows(kl_last=0.1))[0]


def test_p2_falsified_when_onset_moves_earlier_with_n():
    d = _rows()
    m = (d.kind == "curve") & (d.dataset == "laplace") & (d.n == 128) & (d.arm == "mlp")
    d.loc[m, "rel_gap"] = 0.2                                   # onset 500 at n 128, before n 32's 4000
    assert not r.p2(d)[0]


def test_p4_falsified_when_selection_follows_onset():
    d = _rows(onset_small=500)
    m = (d.kind == "fit") & (d.arm != "kernel")
    d.loc[m, "selected"] = 128000                               # selected after every finite onset
    assert not r.p4(d)[0]


def test_missing_cell_counts_against():
    d = _rows()
    d = d[~((d.dataset == "hairpin") & (d.n == 16) & (d.seed == 0) & (d.arm == "kernel"))]
    assert not r.p5(d)[0]
    assert not r.p3(d)[0]
