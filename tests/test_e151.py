"""E151: the control windows are E114's to the last digit; the reader's gates and verdicts work both ways."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "tools" / "core")]

import e114_memorization_all as e114
import e151_copies_selected as e151
import read_e151 as rd
from markov_score.utils import rng_for

OLD = ROOT / "outputs/hpc_E114/e114.csv"


@pytest.mark.skipif(not OLD.exists() or not os.environ.get("MSD_HAIRPIN_DIR"), reason="frozen output or data not here")
@pytest.mark.parametrize("ds, k, n", [("laplace", 0, 32), ("field", 0, 32), ("hairpin", 0, 16), ("calcium", 7, 16), ("alanine", 0, 16)])
def test_the_control_is_that_of_e114(ds, k, n):
    W = e151.real_windows(e151.SETTINGS, ds, k, 1, n)
    got = e114.memorization(W["C"], np.asarray(W["A"], float), W["N"], rng_for("e114-match", ds, k, 1, n, "control"))
    r = pd.read_csv(OLD, low_memory=False)
    r = r[(r.part == "mem") & (r.arm == "control") & (r.dataset == ds) & (r.seed == 1) & (r.n == n)].iloc[0]
    assert got["frac_mem"] == pytest.approx(r.frac_mem, abs=1e-12) and got["med_ratio"] == pytest.approx(r.med_ratio, abs=1e-9)


def _rows(mlp=0.0, window=0.0):
    share = {"mlp": mlp, "window": window, "transformer": .01, "control": .005}
    return pd.DataFrame([dict(dataset=ds, k=k, seed=s, n=n, arm=a, frac_mem=share[a], med_ratio=1.0, part="mem")
                         for ds, k, s, n, a in sorted(rd.expected())])


def test_gates():
    c = _rows()
    assert rd.gate_g1(c, c[c.n != 2048])[0] and rd.gate_g2(c)[0]
    assert not rd.gate_g1(c.assign(med_ratio=1.001), c)[0]
    assert not rd.gate_g2(c.iloc[1:])[0]


def test_verdicts():
    assert [v[0] for v in rd.verdicts(_rows()).values()] == [True] * 3
    assert [v[0] for v in rd.verdicts(_rows(mlp=.1, window=.03)).values()] == [False] * 3
