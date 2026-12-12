"""E114: the memorization metric, the stretch cutter and the reader's predictions."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "core"))
import e114_memorization_all as e114  # noqa: E402
import read_e114 as r  # noqa: E402


def test_copies_are_flagged_and_fresh_samples_are_not():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((50, 32))
    N = rng.standard_normal((50, 32))
    copies = A[:10] + 1e-3 * rng.standard_normal((10, 32))
    fresh = rng.standard_normal((40, 32))
    m = e114.memorization(np.concatenate([copies, fresh]), A, N, np.random.default_rng(1))
    assert abs(m["frac_mem"] - 10 / 50) < 1e-12
    m0 = e114.memorization(fresh, A, N, np.random.default_rng(1))
    assert m0["frac_mem"] == 0.0 and 0.8 < m0["med_ratio"] < 1.25


def test_stretches_cut_every_window():
    X = np.arange(2 * 10, dtype=float).reshape(2, 10)
    S = e114.stretches(X, 4)
    assert S.shape == (2 * 7, 4)
    assert np.array_equal(S[0], [0, 1, 2, 3]) and np.array_equal(S[7], [10, 11, 12, 13])
    Y = np.zeros((3, 8, 2))
    assert e114.stretches(Y, 5).shape == (3 * 4, 5, 2)


def _rows(frac_kernel=0.0, frac_tfm=0.0, ratio=1.0):
    rows = []
    for ds, (sizes, seeds) in r.CELLS.items():
        for n in sizes:
            for s in seeds:
                for a in (*r.arms_of(ds), "control"):
                    f = frac_kernel if a in r.KERNELS else frac_tfm if a in r.NETS else 0.0
                    rows.append(dict(part="mem", dataset=ds, seed=s, n=n, arm=a, frac_mem=f, med_ratio=ratio,
                                     q05_ratio=0.5, n_samples=100, reproduced=1, pair_sw2=0.1, pair_sw2_e110=0.1))
        for a in (*r.arms_of(ds), "control"):
            rows.append(dict(part="long", dataset=ds, seed=0, n=sizes[0], arm=a, frac_mem=0.0, med_ratio=1.0,
                             q05_ratio=0.5, n_samples=1000))
        rows.append(dict(part="floor", dataset=ds, seed=0, n=sizes[0], arm="test_halves", L=32))
    return pd.DataFrame(rows)


def test_predictions_confirmed_on_clean_rows():
    d = _rows()
    assert r.g1(d)[0] and r.g2(d)[0]
    assert r.p1(d)[0] and r.p2(d)[0] and r.p3(d)[0]


def test_predictions_falsified_by_copies_and_low_ratio():
    assert not r.p1(_rows(frac_kernel=0.01))[0]
    assert not r.p2(_rows(frac_tfm=0.05))[0]
    assert r.p2(_rows(frac_tfm=0.01))[0]
    assert not r.p3(_rows(ratio=0.7))[0]


def test_missing_cell_counts_against():
    d = _rows()
    d = d[~((d.dataset == "hairpin") & (d.seed == 3) & (d.arm == "kernel"))]
    assert not r.p1(d)[0] and not r.g2(d)[0]
