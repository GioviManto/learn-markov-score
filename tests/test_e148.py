"""E148: the chosen network is the one whose weights were saved, and the reader's gates and predictions work both ways."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "tools" / "core")]

import read_e148 as rd  # noqa: E402


def _nets():
    rows = []
    for size, lr, val, chosen in (("S", 1e-3, .5, 0), ("S", 3e-3, .4, 1), ("M", 1e-3, .3, 1), ("M", 3e-3, .6, 0)):
        rows.append(dict(family="gen_synth", key="laplace", seed=0, n=32, arm="transformer", size=size, lr=lr, val=val,
                         chosen_lr=chosen, stack=f"st_{size}"))
    return pd.DataFrame(rows)


def test_the_lowest_validation_loss_chooses_and_must_have_saved_weights():
    import e148_paper_length_gen as e148
    size, r = e148.pick_networks(_nets(), "gen_synth", "laplace", 0, 32)["transformer"]
    assert (size, r.lr) == ("M", 1e-3)
    bad = _nets().assign(chosen_lr=0)
    with pytest.raises(RuntimeError, match="not the one whose weights were saved"):
        e148.pick_networks(bad, "gen_synth", "laplace", 0, 32)
    with pytest.raises(KeyError):
        e148.pick_networks(_nets(), "gen_synth", "laplace", 1, 32)


def _run(growth=1.0, coverage=.87, var=5.0, dwell=.9, crps=.5):
    d = {}
    for part in ("dsm", "gen", "cond", "slide128"):
        rows = []
        for (ds, n), arms in rd.expected(part).items():
            ks = range(1, 11) if (part == "slide128" and ds == "calcium") else (7,) if ds == "calcium" else (0,)
            for k in ks:
                for s in range(rd.SEEDS[ds]):
                    base = dict(dataset=ds, k=k, seed=s, n=n)
                    if part == "dsm":
                        rows += [{**base, "kind": "net", "arm": a, "L": 32, "e147_test": .01} for a in ("transformer", "window", "mlp")
                                 if ds != "alanine" or a == "transformer"]
                    rows += [{**base, "kind": part, "arm": a, "task": t, "L": L, "dsm": .3 * (growth if L == 2048 else 1),
                              "excess": .01, "crps": crps, "coverage": coverage, "var_gen": var, "var_ref": 1.0,
                              "dwell_ratio": dwell, "acf1_gen": .8} for a, t, L in arms]
        d[part] = pd.DataFrame(rows)
    return d


def test_gates_and_predictions_both_ways():
    d = _run()
    assert rd.gate_g3(d) == [] and rd.gate_g2(d) < 1e-9
    assert rd.p1(d)[0] and not rd.p1(_run(growth=1.05))[0]
    assert rd.p4(d)[0] and not rd.p4(_run(coverage=.95))[0]
    assert rd.p6(d)[0] and not rd.p6(_run(var=2.0))[0]
    assert rd.p7(d)[0] and not rd.p7(_run(dwell=.7))[0]
    lost = {**d, "cond": d["cond"][~((d["cond"].dataset == "field") & (d["cond"].seed == 3))]}
    assert any("cond field" in m for m in rd.gate_g3(lost))
    off = {**d, "dsm": d["dsm"].assign(excess=.0102)}
    assert rd.gate_g2(off) > 1e-3


def test_predictions_against_the_kernel():
    d = _run()
    ker = d["dsm"][(d["dsm"].kind == "dsm") & (d["dsm"].arm == "tfm_slide")].assign(arm="kernel")
    lower = ker.assign(dsm=ker.dsm + np.where(ker.dataset == "calcium", .01, -.01))
    assert rd.p2(d, lower)[0] and not rd.p2(d, ker.assign(dsm=ker.dsm + .01))[0]
    c = d["cond"][d["cond"].arm == "transformer_replace"].assign(arm="kernel_cond")
    assert rd.p3(d, c.assign(crps=.4))[0] and not rd.p3(d, c.assign(crps=.6))[0]


def test_the_frozen_rows_the_reader_needs_exist():
    if not (rd.O / "hpc_E126" / "e126.csv").exists():
        pytest.skip("frozen outputs are not in this checkout")
    e110, e112, e126 = rd.frozen("hpc_E110_*/e110.csv"), rd.frozen("hpc_E112_*/e112.csv"), rd.frozen("hpc_E126/e126.csv")
    for ds, top in rd.TOP.items():
        k = e110[(e110.kind == "dsm") & (e110.arm == "kernel") & (e110.L == 2048) & (e110.dataset == ds) & (e110.n == top)]
        assert len(k) == rd.SEEDS[ds] and not k.duplicated(rd.CELL).any(), ds
    for ds in rd.ONE_D:
        for task in ("impute", "forecast"):
            c = e112[(e112.arm == "kernel_cond") & (e112.task == task) & (e112.dataset == ds) & (e112.n == rd.TOP[ds])]
            assert len(c) == rd.SEEDS[ds], (ds, task)
    for ds in ("laplace", "field", "hairpin"):
        assert len(e126[(e126.kind == "gen") & (e126.arm == "kernel") & (e126.L == 512) & (e126.dataset == ds) & (e126.seed == 0)]) == 1
    assert (rd.O / "hpc_E126" / "samples" / "laplace_k0_s0_n2048.npz").exists()
