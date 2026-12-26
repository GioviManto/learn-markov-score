"""E150: the cells are E120's with E146's averaged weights, every window is kept; the reader's gates and verdicts."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "tools" / "core")]

import e120_nn_distributions as e120
import e146_nets_averaged as e146
import e150_memorization_averaged as e150
import read_e150 as rd

QUICK = {**e150.SETTINGS, **e150.QUICK}


def _num(rows, kind, col):
    return [r[col] for r in rows if r["kind"] == kind]


def test_only_the_averaging_changes(tmp_path):
    raw = e150._cell(({**QUICK, "ema_decay": 0.0}, "laplace", 32, 0, "mlp", str(tmp_path / "a")))
    old = e120._task_dyn((QUICK, "laplace", 32, 0, "mlp", str(tmp_path / "b")))
    assert _num(raw, "curve", "test_dsm") == _num(old, "curve", "test_dsm")
    assert _num(raw, "mem", "nn_kl") == _num(old, "mem", "nn_kl")


def test_selected_and_last_are_those_of_e146(tmp_path):
    new = e150._cell((QUICK, "laplace", 32, 0, "mlp", str(tmp_path / "a")))
    cfg = {**e146.SETTINGS, **e146.QUICK, "e120_overrides": {**e146.QUICK["e120_overrides"], "sizes": {"laplace": (32,)}}}
    old = e146._memo_cell((cfg, "laplace", 32, 0, "mlp", "averaged", str(tmp_path / "b")))
    pick = lambda rows: {r["which"]: r["nn_kl"] for r in rows if r["kind"] == "mem"}  # noqa: E731
    assert {k: pick(new)[k] for k in ("selected", "last")} == {k: pick(old)[k] for k in ("selected", "last")}


def test_every_generated_window_is_kept(tmp_path):
    rows = e150._cell((QUICK, "laplace", 32, 0, "mlp", str(tmp_path)))
    z = np.load(tmp_path / "gen/laplace_n32_s0_mlp.npz")
    d = np.load(tmp_path / "arrays_dyn/laplace_n32_s0_mlp.npz")
    A = e150.e117.data_of(QUICK, "laplace", 0, 32)["A"]
    mem = [r for r in rows if r["kind"] == "mem"]
    assert len(z.files) == len(mem)
    for r in mem:
        G = z["last" if r["which"] == "last" and "last" in z.files else f"ck{r['step']}"]
        assert G.shape == (QUICK["n_gen"], 32)
        assert np.allclose(e150.e117.nn_two(G.astype(float), A)[0], d[f"{r['which']}_d1"], atol=1e-4)


def _table(last_window=0.1, shift=1.0, sel_at_last=False):
    rows = []
    for ds, n in rd.CELLS.items():
        for s in rd.SEEDS:
            for a in rd.NETS:
                k = dict(dataset=ds, n=n, seed=s, arm=a, failed=0)
                kl = {"transformer": (.1, .2, 3.), "mlp": (2., 1.5, 3.5), "window": (.1, .1, last_window)}[a]
                sel = 400 if sel_at_last else 200
                for i, ck in enumerate((100, 200, 400)):
                    rows.append({**k, "kind": "curve", "step": ck, "train_dsm": .2, "test_dsm": .3 * shift, "val": .3})
                    tag = "selected" if ck == sel else ("last" if ck == 400 else f"ck{ck}")
                    rows.append({**k, "kind": "mem", "step": ck, "which": tag, "nn_kl": kl[i], "f_mem": 0.})
                if sel_at_last:
                    rows.append({**k, "kind": "mem", "step": 400, "which": "last", "nn_kl": kl[2], "f_mem": 0.})
                rows.append({**k, "kind": "fit", "selected": sel, "last": 400})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("sel_at_last", [False, True])
def test_reader_gates(sel_at_last):
    d = _table(sel_at_last=sel_at_last)
    old = d[(d.kind != "mem") | d.which.isin(["selected", "last"])].assign(weights="averaged")
    assert rd.gate_g1(d)[0] and rd.gate_g2(d, old)[0]
    assert not rd.gate_g2(_table(shift=1.1, sel_at_last=sel_at_last), old)[0]
    assert not rd.gate_g2(_table(last_window=.5, sel_at_last=sel_at_last), old)[0]
    assert not rd.gate_g1(d[~((d.seed == 3) & (d.arm == "mlp"))])[0]
    assert not rd.gate_g1(d.drop(d.index[(d.kind == "mem") & (d.step == 100)][0]))[0]


def test_reader_verdicts():
    good, bad = rd.verdicts(_table()), rd.verdicts(_table(last_window=5.))
    assert [v[0] for v in good.values()] == [True] * 4
    assert [v[0] for v in bad.values()] == [True, False, True, True]


@pytest.mark.skipif(not os.environ.get("MSD_HAIRPIN_DIR"), reason="hairpin data not here")
def test_the_submit_script_knows_it():
    assert "e150)" in (ROOT / "hpc/icml_submit.sh").read_text()
