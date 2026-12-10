"""E110's long-range metrics, the attention-budget chunking and the reader's verdict logic."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "tools" / "core"))
import e110_long_sequences as e110  # noqa: E402

CFG = dict(acf_long_lags=256, dwell_min_runs=20)


def _telegraph(rng, m, L, p_switch):
    """Two-state signal (+1/-1) that switches with probability p_switch per step: mean dwell 1 / p_switch."""
    flips = rng.random((m, L)) < p_switch
    s = np.cumsum(flips, axis=1) % 2
    return 2.0 * s - 1.0


def test_runs_excludes_edge_runs_and_counts_complete_ones():
    x = np.array([[1, 1, -1, -1, -1, 1, 1, 1, 1, -1]], dtype=float)
    r = e110._runs(x, np.array([0.0]))
    assert sorted(r.tolist()) == [3, 4]                  # the first run (2) and the last (1) touch an edge


def test_dwell_ratio_tracks_switching_rate():
    rng = np.random.default_rng(0)
    R = _telegraph(rng, 64, 512, 0.05)
    G_same = _telegraph(rng, 64, 512, 0.05)
    G_fast = _telegraph(rng, 64, 512, 0.10)
    same, fast = e110.long_metrics(G_same, R, CFG), e110.long_metrics(G_fast, R, CFG)
    assert abs(same["dwell_ratio"] - 1.0) < 0.1
    assert abs(fast["dwell_ratio"] - 0.5) < 0.1
    assert fast["dwell_w1"] > 3 * same["dwell_w1"]
    assert same["acf_long_lags"] == 128                  # min(256, L / 4)


def test_dwell_is_nan_with_too_few_runs():
    x = np.ones((4, 64))
    m = e110.long_metrics(x, x, CFG)
    assert np.isnan(m["dwell_w1"]) and np.isnan(m["dwell_ratio"])


def test_vector_states_pool_channels():
    rng = np.random.default_rng(1)
    R = np.stack([_telegraph(rng, 16, 256, 0.05), _telegraph(rng, 16, 256, 0.05)], axis=-1)
    m = e110.long_metrics(R, R, CFG)
    assert m["dwell_w1"] == 0.0 and m["acf_long_err"] == 0.0


def test_chunk_keeps_attention_under_budget():
    torch = pytest.importorskip("torch")
    from markov_score import nn_torch as nt
    model = nt.build("transformer", 32, d=8, heads=2, layers=1)
    seen = []
    orig = model.forward

    def spy(x, t):
        seen.append(x.shape[0])
        return orig(x, t)
    model.forward = spy
    pm = e110.chunked(model, 256, budget=4 * 256 * 256)
    out = pm(np.zeros((10, 256)), 0.5)
    assert out.shape == (10, 256) and max(seen) <= 4
    del torch


def _fake_rows():
    rows = []
    for ds, sizes in e110_sizes().items():
        seeds = range(4) if ds in ("calcium", "alanine") else range(8)
        k = 7 if ds == "calcium" else 0
        for n in sizes:
            for s in seeds:
                for L in (32, 128, 512, 2048):
                    for arm, base, slope in (("kernel", 0.25, 0.0), ("window", 0.27, 0.0), ("transformer", 0.26, 0.05),
                                             ("tfm_d512", 0.26, 0.0)):
                        dsm = base * (1 + slope * np.log2(L / 32))
                        rows.append(dict(dataset=ds, k=k, seed=s, n=n, kind="dsm", arm=arm, L=L, dsm=dsm,
                                         excess=0.01 if arm == "kernel" else 0.03))
                    for arm, v in (("kernel", 0.1), ("transformer", 0.3 if L > 32 else 0.12), ("oracle", 0.05),
                                   ("exact", 0.05)):
                        rows.append(dict(dataset=ds, k=k, seed=s, n=n, kind="gen", arm=arm, L=L, pair_sw2=v,
                                         dwell_w1=v))
    return pd.DataFrame(rows)


def e110_sizes():
    import read_e110
    return read_e110.SIZES


def test_reader_verdicts_on_a_constructed_table(monkeypatch):
    import read_e110
    d = _fake_rows()
    P = read_e110.predictions(d)
    assert P["P1"][0] and P["P2"][0] and P["P3"][0] and P["P4"][0] and P["P5"][0] and P["P6"][0]
    assert all(v[2] for v in read_e110.g2(d).values())
    d2 = d[~((d.dataset == "hairpin") & (d.seed == 0) & (d.arm == "kernel") & (d.kind == "gen"))]
    assert read_e110.paired(d2, "hairpin", 256, 2048, "kernel", "transformer", "pair_sw2") == (7, 8)
