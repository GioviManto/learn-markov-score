"""read_e156: the registered grid, the best of six, the ratios and the verdicts on made-up tables."""
import itertools
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "core"))
import read_e156 as r  # noqa: E402

LEVEL = {"bigru": 2.0, "tcn": 4.0, "unet": 4.0, "transformer": 4.0, "window": 6.0, "mlp": 40.0}


def _nets(level=LEVEL):
    """Excess loss c * level / n in every seed: the network needs level times as many sequences as a kernel at 1 / n."""
    return pd.DataFrame([dict(family="synth", key=k, seed=s, n=n, arm=a, test=v * (1 + 0.01 * s) / n) for (a, v), k, n, s in
                         itertools.product(level.items(), r.CHAINS, r.NS, range(8))])


def _kernel(c=1.0):
    return pd.DataFrame([dict(dataset=k, n=n, seed=s, excess=c * (1 + 0.01 * s) / n) for k, n, s in itertools.product(r.CHAINS, r.NS, range(8))])


def test_the_grid_is_the_registered_one():
    assert len(r.WANT) == 2808
    d = pd.DataFrame(sorted(r.WANT), columns=["family", "key", "seed", "n", "arm", "size", "lr"]).assign(test=1.0, val=1.0)
    d["init_hash"] = d.index
    assert r.gate_g1(d)[0]
    assert not r.gate_g1(d.iloc[1:])[0]
    assert not r.gate_g1(d.assign(init_hash=0))[0]
    assert not r.gate_g1(pd.concat([d, d.iloc[:1]]))[0]


def test_the_best_of_six_and_its_ratios():
    t = r.compare(_nets(), _kernel())
    assert (t.best == "bigru").all() and (t.kernel_lower == 8).all()
    assert t.factor.to_numpy() == pytest.approx(2.0)
    assert t.sequences[t.reached].to_numpy() == pytest.approx(2.0)
    assert not t.loc[("laplace", 32768), "reached"]


def test_the_verdicts():
    nets, em, ml = _nets(), r.compare(_nets(), _kernel()), r.compare(_nets(), _kernel(0.05))
    v = {name: ok for name, ok, _ in r.predictions(nets, em, ml)}
    assert v == {"P1": True, "P2": True, "P3": False, "P4": True, "P5": True}          # P3: here the kernel also wins at n = 32
    weak = _nets({**LEVEL, "bigru": 0.5})
    v = {name: ok for name, ok, _ in r.predictions(weak, r.compare(weak, _kernel()), r.compare(weak, _kernel(0.05)))}
    assert not v["P1"] and not v["P3"] and not v["P4"]


def test_agreement_with_the_other_training_sets():
    a = _nets()
    b = a[a.key == "laplace"].assign(family="laplace03")
    assert r.gate_g3(a, b)[0]
    assert not r.gate_g3(a, b.assign(test=2 * b.test))[0]
