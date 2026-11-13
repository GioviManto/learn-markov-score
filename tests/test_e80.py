"""E80: the driver's arms are the registered ones and train under E55's recipe; the reader keeps the learning rate with
the lowest VALIDATION error, counts a missing cell against its arm, and its verdicts follow the registered wording."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "tools" / "core"))
pytest.importorskip("torch")
import e80_nets_at_best as e80  # noqa: E402
import read_e80  # noqa: E402

QUICK = dict(e80.SETTINGS, **e80.QUICK)


def test_the_arms_are_the_registered_ones_with_the_papers_two_networks():
    reg = json.loads((ROOT / "experiments/registry/E80.json").read_text())
    for arm in e80.ARMS:
        assert arm in reg["design"], arm
    assert tuple(e80.ARMS) == read_e80.ARMS
    assert e80.SETTINGS["steps"] == 2 ** 17 and e80.SETTINGS["lrs"] == (1e-3, 3e-4)
    assert tuple(e80.SETTINGS["seeds"]) == read_e80.SEEDS and tuple(e80.SETTINGS["sizes"]) == read_e80.SIZES
    from markov_score import nn_torch as nt
    assert nt.n_params(e80.build("mlp_h128", 0)) == 26_016          # the paper's global MLP
    assert nt.n_params(e80.build("window_r4_w64", 0)) == 5_505      # the paper's window CNN
    assert nt.n_params(e80.build("bigru_h32", 0)) == 15_169         # E03's best network


def test_the_checkpoint_ladder_ends_at_the_budget():
    assert e80.HALF_OCTAVES[0] == 512 and e80.HALF_OCTAVES[-1] == 2 ** 17
    assert all(b > a for a, b in zip(e80.HALF_OCTAVES, e80.HALF_OCTAVES[1:]))


def test_a_fit_selects_on_validation_and_scores_the_selected_checkpoint():
    A, val, _, _ = e80.e03._cell_common(QUICK, 0, 32)
    mean_fn, info = e80.fit_net(QUICK, A, val, "window_r4_w64", 1e-3, 0, 32)
    curve = {int(k): float(v) for k, v in (item.split(":") for item in info["val_curve"].split(";"))}
    assert info["checkpoint"] == min(curve, key=curve.get)
    assert info["val_risk"] == pytest.approx(curve[info["checkpoint"]], rel=1e-5)
    # the function returned is the selected checkpoint's: its validation error is the recorded one
    assert e80.e03._risk(e80.e58.score_pairs(mean_fn, val)) == pytest.approx(info["val_risk"], rel=1e-6)


def test_the_same_seed_gives_the_same_network():
    a, b = e80.build("bigru_h32", 7), e80.build("bigru_h32", 7)
    for p, q in zip(a.parameters(), b.parameters()):
        assert bool((p == q).all())


# ---------------------------------------------------------------------------------------- the reader

def _frame(value_fn, missing=()):
    rows = []
    for s in read_e80.SEEDS:
        for n in read_e80.SIZES:
            for a in read_e80.ARMS:
                for lr in read_e80.LRS:
                    if (s, n, a, lr) in missing:
                        continue
                    test, val = value_fn(s, n, a, lr)
                    rows.append({"seed": s, "n_chains": n, "arm": a, "lr": lr, "risk": test, "risk_pooled": test,
                                 "val_risk": val, "test_bundle": f"b{s}", "failed": 0, "at_cap": 0, "checkpoint": 1024})
    return pd.DataFrame(rows)


def _refs(em=0.02, clean=0.007):
    idx = pd.MultiIndex.from_product([read_e80.SEEDS, (2048,)], names=["seed", "n_chains"])
    return {"mixture_em": pd.Series(em, index=idx), "energy_clean": pd.Series(clean, index=idx),
            "e03_test_bundle": pd.Series({s: f"b{s}" for s in read_e80.SEEDS})}


def test_the_learning_rate_is_chosen_on_validation_not_on_test():
    # the 3e-4 fit has the better TEST error but the worse VALIDATION error: it must not be chosen
    df = _frame(lambda s, n, a, lr: (0.05, 0.10) if lr == 3e-4 else (0.08, 0.09))
    best = read_e80.select_lr(df)
    assert set(best.lr) == {1e-3} and np.allclose(best.risk, 0.08)


def test_a_missing_learning_rate_counts_against_the_arm():
    df = _frame(lambda s, n, a, lr: (0.05, 0.05), missing={(1, 2048, "bigru_h32", 3e-4)})
    best = read_e80.select_lr(df)
    assert best[(best.seed == 1) & (best.n_chains == 2048) & (best.arm == "bigru_h32")].empty
    g = read_e80.gates(df, _refs()["e03_test_bundle"])
    assert g["G1"] and not g["G2"] and g["missing"] == [(1, 2048, "bigru_h32", 3e-4)]
    v = read_e80.verdicts(best, _refs())
    assert not v["P1"]                                       # "every arm, every seed" cannot hold with a hole


def test_a_wrong_test_bundle_fails_the_pairing_gate():
    df = _frame(lambda s, n, a, lr: (0.05, 0.05))
    df.loc[0, "test_bundle"] = "other"
    assert not read_e80.gates(df, _refs()["e03_test_bundle"])["G1"]


def test_the_verdicts_follow_the_registered_wording():
    def scenario(s, n, a, lr):
        level = {2048: 0.05, 8192: 0.03, 32768: 0.015, 131072: 0.010}[n]      # the best network, bigru_h128
        r = level if a == "bigru_h128" else level * 2
        if a == "window_r4_w256":
            r = 0.06
        if a == "window_r4_w64":
            r = 0.11
        if a == "mlp_h128":
            r = 0.12
        return r, r
    v = read_e80.verdicts(read_e80.select_lr(_frame(scenario)), _refs(em=0.02, clean=0.007))
    assert v["P1"] and v["P2"] and v["P3"] and v["P4"] and v["P5"] and v["P6"]
    assert v["numbers"]["crossing_N"] == 32768 and v["numbers"]["best_network"][32768][0] == "bigru_h128"
    # the best network already below the mixture at N = 8192: P2 says 'not at 8192'
    early = read_e80.verdicts(read_e80.select_lr(_frame(lambda s, n, a, lr: (0.01, 0.01) if n >= 8192 else (0.05, 0.05))),
                              _refs(em=0.02, clean=0.007))
    assert early["numbers"]["crossing_N"] == 8192 and not early["P2"]
    # a network that reaches the mixture at N = 2048 falsifies P1
    low = read_e80.verdicts(read_e80.select_lr(_frame(lambda s, n, a, lr: (0.015, 0.015))), _refs(em=0.02, clean=0.007))
    assert not low["P1"]
    # a window CNN that stays on its plateau falsifies P4 and keeps P5
    flat = read_e80.verdicts(read_e80.select_lr(_frame(lambda s, n, a, lr: (0.115, 0.115))), _refs())
    assert not flat["P4"] and flat["P5"] and flat["P6"]


def test_the_frozen_references_load_and_cover_the_four_seeds():
    refs = read_e80.references()
    for s in read_e80.SEEDS:
        assert np.isfinite(refs["mixture_em"][(s, 2048)]) and np.isfinite(refs["energy_clean"][(s, 2048)])
        assert isinstance(refs["e03_test_bundle"][s], str)
    assert 0.015 < float(np.mean([refs["mixture_em"][(s, 2048)] for s in read_e80.SEEDS])) < 0.03
