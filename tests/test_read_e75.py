"""read_e75's verdicts on made-up tables in both directions, and its gates."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "core"))
import read_e75 as r  # noqa: E402

LADDER = (21, 51, 101, 201, 401, 801)
LEVELS = (0.005,) + r.TWELVE
RATE = {"gauss": 0.15, "bimodal": 0.14, "student": 0.06, "laplace": 0.03, "uniform": 0.012, "spiky": 0.008}


def _err(k, n, t):
    if k in ("gauss", "bimodal"):                        # spectral; small t needs about twice the points
        return min(1.0, (1e4 if t < 0.05 else 1.0) * np.exp(-RATE[k] * n))
    return min(1.0, (10.0 if t < 0.05 else 1.0) * (40.0 / n) ** 2 * RATE[k] ** 0.5)


def world(edit=None, learned_ratio=None, timing=True):
    rows = []
    for k in RATE:
        for s in r.SEEDS:
            for n in LADDER:
                for t in LEVELS:
                    e = _err(k, n, t) * (1 + 0.01 * s)
                    rows.append({"part": "oracle", "kernel": k, "seed": s, "n_grid": n, "half_width": 8.0, "t": t,
                                 "sq_err": e**2, "sq_ref": 1.0, "risk_level": e})
            for hw in (4.0, 8.0):
                for t in LEVELS:
                    e = (1e-2 if k == "student" else 1e-5) if hw == 4.0 else 1e-7
                    rows.append({"part": "halfwidth", "kernel": k, "seed": s, "n_grid": int(2 * hw / 0.04) + 1,
                                 "half_width": hw, "t": t, "sq_err": e**2, "sq_ref": 1.0, "risk_level": e})
    o = pd.DataFrame(rows)
    if edit:
        edit(o)
    lr_rows = []
    ratio = learned_ratio or {"spiky": 1.5}
    for k in RATE:
        for s in r.SEEDS:
            for n in (101, 401):
                v = 0.03 * (ratio.get(k, 1.05) if n == 101 else 1.0)
                lr_rows.append({"kernel": k, "seed": s, "n_grid": n, "t": 0.05, "test_pooled_twelve": v})
    tm = pd.DataFrame({"n_grid": [101, 401], "ms_per_sequence_all_levels": [1.0, 5.0]}) if timing else None
    return {"oracle": o, "learned": pd.DataFrame(lr_rows), "timing": tm, "timing_laptop": None,
            "g1": pd.Series({k: 1e-6 for k in RATE})}


def _ok(data):
    return {k: ok for k, (ok, _) in r.verdicts(data).items()}


def test_all_confirmed_in_the_designed_world():
    v = r.verdicts(world())
    assert all(ok for ok, _ in v.values()), v


def test_each_prediction_can_fail():
    def swap_order(o):
        o.loc[o.kernel == "gauss", "risk_level"] = 0.5
    assert not _ok(world(swap_order))["P1"]

    def smooth_not_spectral(o):
        o.loc[(o.kernel == "bimodal") & (o.n_grid == 101), "risk_level"] = 1e-5
    assert not _ok(world(smooth_not_spectral))["P2"]

    def small_t_easy(o):
        o.loc[(o.kernel == "laplace") & (o.t == 0.005), "risk_level"] = 1e-6     # small t no harder than t = 0.05
    assert not _ok(world(small_t_easy))["P3"]

    assert not _ok(world(learned_ratio={"spiky": 1.05}))["P4"]
    assert not _ok(world(learned_ratio={"spiky": 1.5, "laplace": 1.3}))["P4"]

    d = world()
    d["timing"] = pd.DataFrame({"n_grid": [101, 401], "ms_per_sequence_all_levels": [2.0, 5.0]})
    assert not _ok(d)["P5"]
    assert _ok(world(timing=False))["P5"] is None

    def tails_harmless(o):
        o.loc[(o.part == "halfwidth") & (o.kernel == "student"), "risk_level"] = 1e-5
        o.loc[(o.part == "halfwidth") & (o.kernel == "student"), "sq_err"] = 1e-10
    assert not _ok(world(tails_harmless))["P6"]


def test_missing_seed_counts_against():
    def drop(o):
        o.drop(o[(o.kernel == "gauss") & (o.n_grid == 101) & (o.seed == 2)].index, inplace=True)
    assert not _ok(world(drop))["P2"]


def test_gates(tmp_path):
    d = tmp_path / "outputs" / "E75"
    d.mkdir(parents=True)
    row = {"part": "oracle", "kernel": "gauss", "seed": 0, "n_grid": 21, "half_width": 8.0, "t": 0.05,
           "sq_err": 1.0, "sq_ref": 1.0, "risk_level": 1.0}
    pd.DataFrame([row]).to_csv(d / "oracle.csv", index=False)
    pd.DataFrame([{"kernel": "gauss", "seed": 0, "g1_rel": 1e-8}, {"kernel": "uniform", "seed": 0, "g1_rel": 1e-3}]
                 ).to_csv(d / "bundles.csv", index=False)
    assert r.load(tmp_path)["learned"] is None                    # uniform exempt from G1
    pd.DataFrame([row, row]).to_csv(d / "oracle.csv", index=False)
    with pytest.raises(AssertionError):
        r.load(tmp_path)
    pd.DataFrame([row]).to_csv(d / "oracle.csv", index=False)
    pd.DataFrame([{"kernel": "spiky", "seed": 0, "g1_rel": 1e-3}]).to_csv(d / "bundles.csv", index=False)
    with pytest.raises(AssertionError):
        r.load(tmp_path)
