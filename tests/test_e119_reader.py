"""E119's reader: gate and prediction logic on constructed frames (no cluster output needed)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "core"))
import read_e119 as r  # noqa: E402

ARMS = ("tfm_plain", "tfm_biasfix", "tfm_local", "tfm_slide", "tfm_avg", "mlp_slide", "mlp_avg", "window_slide")


def _frames(slide_growth=1.0, biasfix=None):
    """E119 and E110 frames: every network 0.30 at L = 32; the plain transformer doubles by 2048; tfm_slide grows by
    `slide_growth`; tfm_biasfix by `biasfix(L)` of the plain's excess."""
    rows, rows110 = [], []
    for ds in r.DATASETS:
        k = r.K.get(ds, 0)
        for n in r.SIZES[ds]:
            for s in r.SEEDS[ds]:
                rows.append(dict(dataset=ds, k=k, seed=s, n=n, kind="fit", arm="transformer", L=32, far_bias_absmax=0.0))
                for L in r.LENGTHS:
                    g = np.log2(L / 32) / 6.0                                   # 0 at 32, 1 at 2048
                    plain = 0.30 * (1 + g)
                    slide = 0.30 * (1 + (slide_growth - 1) * g)
                    fix = plain - (biasfix(L) if biasfix else 0.0) * (plain - slide)
                    val = dict(tfm_plain=plain, tfm_biasfix=fix, tfm_local=slide, tfm_slide=slide, tfm_avg=slide,
                               mlp_slide=0.35, mlp_avg=0.35, window_slide=0.29)
                    for a in ARMS:
                        if a.startswith(("mlp", "window")) and ds not in r.ONE_D:
                            continue
                        rows.append(dict(dataset=ds, k=k, seed=s, n=n, kind="dsm", arm=a, L=L, dsm=val[a]))
                    for a, v in (("transformer", plain), ("window", 0.29), ("kernel", 0.28)):
                        rows110.append(dict(dataset=ds, k=k, seed=s, n=n, kind="dsm", arm=a, L=L, dsm=v))
    return pd.DataFrame(rows), pd.DataFrame(rows110)


def test_gates_pass_on_consistent_frames():
    d, e110 = _frames()
    g = r.gates(d, e110, None)
    for ds in r.DATASETS:
        assert g[f"G1 {ds}"][0]
    assert g["G2"][0] and g["G4"][0]
    assert all(g[f"G3 {ds}"][0] for ds in r.ONE_D)
    assert not g["G5 laplace"][0]                                   # no E112 rows: counted against


def test_p1_confirms_flat_and_falsifies_growth():
    assert r.p1(_frames(1.0)[0])[0]
    assert not r.p1(_frames(1.10)[0])[0]


def test_p4_two_causes():
    d, _ = _frames(1.0, biasfix=lambda L: 0.8 if L <= 128 else 0.2)
    assert r.p4(d)[0]
    d, _ = _frames(1.0, biasfix=lambda L: 0.8)
    assert not r.p4(d)[0]


def test_p6_counts_sign_flips():
    d, e110 = _frames()
    ok, msg = r.p6(d, e110)
    assert ok and msg.startswith("18/18")             # 4 one-dimensional datasets x 2 n x 2 arms + alanine x 2 n


def test_missing_seed_makes_the_median_missing():
    d, _ = _frames()
    d = d[~((d.dataset == "laplace") & (d.seed == 3))]
    assert np.isnan(r.median(d, "dsm", "laplace", 2048, 32, "tfm_slide"))
    assert not r.p1(d)[0]
