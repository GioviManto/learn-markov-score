"""E147's reader: the choice on validation, the sequence ratio, the gates."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools" / "core"), str(ROOT / "experiments")]
import read_e147 as r  # noqa: E402


def _nets(**extra):
    rows = [dict(family="synth", key="laplace", seed=0, n=32, arm="mlp", size=s, lr=lr, val=v, test=t, at_cap=0, chosen_lr=c,
                 init_hash=f"{s}{lr}", **extra)
            for s, lr, v, t, c in (("S", 1e-3, 3.0, 0.1, 1), ("S", 3e-4, 4.0, 0.2, 0), ("M", 1e-3, 1.0, 5.0, 1), ("M", 3e-4, 2.0, 0.3, 0))]
    return pd.DataFrame(rows)


def test_the_choice_uses_validation_only():
    best = r.choose(_nets())
    assert len(best) == 1 and best.iloc[0]["size"] == "M" and best.iloc[0].test == 5.0       # the lowest test loss is not taken


def test_sequence_ratio():
    curve = pd.Series({32: 1.0, 128: 0.25, 512: 0.0625})
    assert r.ratio_at(0.25, curve, 32) == (pytest.approx(4.0), True)
    assert r.ratio_at(0.5, curve, 32) == (pytest.approx(2.0), True)
    assert r.ratio_at(2.0, curve, 32) == (pytest.approx(1.0), True)
    assert r.ratio_at(1e-3, curve, 32) == (r.N_MAX / 32, False)


def test_g1_fails_on_other_data_and_on_a_missing_value():
    ref = pd.DataFrame([dict(kind="eval", family="synth", key="laplace", seed=0, ref="bayes", value=0.3),
                        dict(kind="eval", family="long_hairpin", key="13.24", seed=0, ref="none", value=np.nan)])
    old = pd.DataFrame([dict(family="synth", key="laplace", seed=0, old=0.3)])
    assert r.gate_g1(ref, old)[0]
    assert not r.gate_g1(ref, old.assign(old=0.3001))[0]
    assert not r.gate_g1(ref, old.assign(seed=1))[0]


def test_g2_needs_every_chosen_network():
    nets = _nets()
    re = nets[nets.chosen_lr == 1][["family", "key", "seed", "n", "arm", "size", "test"]]
    assert r.gate_g2(nets, re)[0]
    assert not r.gate_g2(nets, re.iloc[:1])[0]
    assert not r.gate_g2(nets, re.assign(test=re.test * 1.01))[0]


def test_g3_wants_the_registered_grid():
    ok, text = r.gate_g3(_nets())
    assert not ok and "/22392" in text


def test_g5_lists_points_on_the_last_checkpoint():
    d = pd.concat([_nets().assign(seed=s, at_cap=int(s < 3)) for s in range(8)])
    assert len(r.g5(r.choose(d))) == 1
    assert len(r.g5(r.choose(d.assign(at_cap=0)))) == 0
