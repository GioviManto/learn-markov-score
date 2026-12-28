"""E149: the cell list, and the reader's gates and time-to-target on made-up tables."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "tools" / "core")]

import e149_net_timing as e149
import read_e149 as rd


def _old():
    sec = {"em_bp": 3.4, "energy": 2.5, "clean_energy": .48, "mlp": .001, "window": .0025, "transformer": .0117}
    return pd.DataFrame([{"what": "update", "arm": a, "n_chains": 2048, "seconds": v} for a, v in sec.items()]
                        + [{"what": "use", "arm": "bp", "n_chains": 2048, "seconds": .007}])


def _new(noise=1.0, em=1.0):
    old, rows = _old(), []
    for rep in range(3):
        for r in old.itertuples():
            f = (em if r.arm == "energy" else 1) * (noise if rep == 2 else 1)
            sizes = [("", 0)] if r.arm in ("em_bp", "energy", "clean_energy", "bp") else [("S", 128), ("M", 128), ("L", 128), ("M", 64)]
            rows += [{"what": r.what, "arm": r.arm, "size": s, "batch": b, "rep": rep, "seconds": r.seconds * f * (1.5 if b == 128 else 1)}
                     for s, b in sizes]
    return rd.seconds(pd.DataFrame(rows))


def test_every_cell_is_timed_three_times():
    c = e149.cells(e149.SETTINGS)
    assert len(c) == 3 * (4 + 6 * 4)
    assert len({x[1:] for x in c}) == len(c)


@pytest.mark.parametrize("noise, em, want", [(1.1, 1.0, (True, True)), (1.4, 1.0, (False, True)), (1.0, 1.5, (True, False))])
def test_gates(noise, em, want):
    g = rd.gates(_new(noise, em), _old())
    assert (g["G1"][0], g["G2"][0]) == want


def test_time_to_target():
    assert rd.first_time([1, 2, 4], [.3, .2, .1], .2) == 2
    assert rd.first_time([1, 2, 4], [.3, .2, .1], .05) == np.inf


def test_wall_uses_the_most_often_chosen_network():
    e94 = pd.DataFrame([{"arm": "energy_em", "failed": 0, "seed": s, "checkpoint": c, "bayes": .27, "excess": .1 / c}
                        for s in range(4) for c in (10, 100)])
    nets = pd.DataFrame([{"family": "synth", "key": "laplace", "n": 2048, "arm": a, "seed": s, "size": z, "lr": .001,
                          "val": .3 if z == "M" else (.2 if s == 0 else .4), "test_curve": "64:0.05;128:0.01", "checkpoint": 128, "test": .01}
                         for a in rd.NETS3 for s in range(4) for z in ("S", "M")])
    c, v = rd.wall(_new(), nets, e94)
    assert set(c[c.arm == "window"]["size"]) == {"M"}
    t_kernel, t_net, low = v["window"]
    assert low == pytest.approx(.01) and t_kernel == pytest.approx(25.) and t_net == pytest.approx(128 * .0025 * 1.5)


def test_a_curve_that_is_not_the_excess_is_refused():
    """E147 stores the synthetic test curves above the Bayes loss: subtracting it again gave negative losses (28 Dec 2026)."""
    row = {"family": "synth", "key": "laplace", "n": 2048, "seed": 0, "size": "M", "lr": .001, "val": .3, "checkpoint": 128,
           "test": .01, "test_curve": "64:0.32;128:0.28"}
    with pytest.raises(ValueError, match="excess"):
        rd.net_curves(pd.DataFrame([dict(row, arm=a) for a in rd.NETS3]))


def test_no_stored_curve_is_negative():
    f = rd.O / "hpc_E147/nets.csv"
    if not f.exists():
        pytest.skip("E147's table is not here")
    for size, lr, c in rd.net_curves(pd.read_csv(f, dtype={"key": str}, low_memory=False)).values():
        assert c.shape[1] == 16 and (c.to_numpy() > 0).all()
