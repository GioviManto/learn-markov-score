"""E82: the driver scores the TRUE kernel through tree BP at zero error, its networks are E03's screened winners, the
wrong graph (a chain kernel on tree leaves) is measurably wrong even with the true kernel, and the reader's gates and
verdicts follow the registered wording."""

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
import e82_tree as e82  # noqa: E402
import read_e82  # noqa: E402

from markov_score.bp_grid import make_grid  # noqa: E402

QUICK = dict(e82.SETTINGS, **e82.QUICK)


def test_the_networks_are_e03s_screened_winners():
    frozen = json.loads((ROOT / "outputs/E03/winners.json").read_text())
    assert set(e82.SETTINGS["nets"]) == set(frozen) == set(e82.NETS)
    for arch, w in frozen.items():
        mine = e82.SETTINGS["nets"][arch]
        assert mine["hp"] == w["hp"] and mine["lr"] == w["lr"] and mine["mode"] == w["mode"], arch


def test_the_arms_match_the_registry_and_the_reader():
    reg = json.loads((ROOT / "experiments/registry/E82.json").read_text())
    for arm in ("tree_mixture", "tree_energy", "chain_mixture", "lmmse", "mlp", "window", "tcn", "bigru", "transformer", "unet"):
        assert arm in reg["design"] and arm in e82.ARMS and arm in read_e82.ARMS
    assert tuple(e82.SETTINGS["seeds"]) == read_e82.SEEDS and tuple(e82.SETTINGS["sizes"]) == read_e82.SIZES
    assert e82.DEPTH == 5 and e82.N_LEAVES == 32 and max(e82.SETTINGS["tree_mixture_ladder"]) == 600
    assert max(e82.SETTINGS["tree_energy_ladder"]) == 1200


def test_the_true_kernel_scores_zero_on_the_bundle_and_a_chain_reading_does_not():
    bundle = e82.make_bundle(QUICK, "test", 0)
    grid, w = make_grid(QUICK["half_width"], QUICK["grid_size"])
    lk = e82.true_log_k(grid)
    assert e82.e03._risk(e82.pairs_of(e82.tree_mean_fn(QUICK, grid, w, lk), bundle)) < 1e-12
    # the same true kernel read as a chain over the leaves: the wrong graph, a clearly non-zero error
    assert e82.e03._risk(e82.pairs_of(e82.chain_mean_fn(grid, w, lk), bundle)) > 0.05


def test_one_view_groups_use_every_tree_once():
    A = e82.sample(np.random.default_rng(0), 50)
    groups = e82.one_view_groups(A, 0, 50)
    assert len(groups) == 12 and sum(len(g[0]) for g in groups) == 50
    assert all(g[0].shape[1] == 32 for g in groups)


def test_a_tree_fit_runs_and_reports_a_monotone_trace():
    cfg = dict(QUICK, tree_mixture_ladder=(2, 6))
    A = e82.sample(np.random.default_rng(1), 48)
    grid, w = make_grid(cfg["half_width"], cfg["grid_size"])
    val = e82.make_bundle(cfg, "val", 0)
    _, info = e82.fit_tree_kernel(cfg, "tree_mixture", e82.one_view_groups(A, 0, 48), grid, w, val, 0, 48)
    assert info["checkpoint"] in (2, 6) and info["monotone_violation"] <= 1e-9 and np.isfinite(info["fit_rho"])
    assert info["n_params"] == 25


# ---------------------------------------------------------------------------------------- the reader

def _frame(value, missing=(), drop=0.0):
    rows = []
    for s in read_e82.SEEDS:
        for n in read_e82.SIZES:
            for a in read_e82.ARMS:
                if (s, n, a) in missing:
                    continue
                r = value(s, n, a)
                rows.append({"seed": s, "n_chains": n, "arm": a, "risk": r, "risk_pooled": r, "failed": 0,
                             "monotone_violation": drop if a == "tree_mixture" else np.nan, "sec_per_iter": 1.0})
    return pd.DataFrame(rows)


def _good(s, n, a):
    scale = {128: 4.0, 512: 2.0, 2048: 1.0}[n]
    base = {"tree_mixture": 0.02, "tree_energy": 0.025, "chain_mixture": 0.12, "lmmse": 0.14, "mlp": 0.2, "window": 0.11,
            "tcn": 0.07, "bigru": 0.06, "transformer": 0.065, "unet": 0.068}[a]
    return base * (scale if a not in ("lmmse", "chain_mixture") else 1.0)


def _gates_frame(g1=1e-14, g2=1e-5):
    return pd.DataFrame([{"gate": "G1", "t": 0.05, "rel_error": g1}, {"gate": "G2", "t": 0.05, "rel_error": g2}])


def test_the_gates_pass_and_fail_as_registered():
    df = _frame(_good)
    g = read_e82.gates(df, _gates_frame())
    assert g["G1"] and g["G2"] and g["G3"]
    assert not read_e82.gates(df, _gates_frame(g1=1e-6))["G1"]
    assert not read_e82.gates(df, _gates_frame(g2=2e-3))["G2"]
    assert not read_e82.gates(_frame(_good, drop=1e-6), _gates_frame())["G3"]
    assert not read_e82.gates(_frame(_good, missing={(0, 128, "tree_mixture")}), _gates_frame())["G3"]
    empty = read_e82.gates(df, pd.DataFrame(columns=["gate", "t", "rel_error"]))
    assert not empty["G1"] and not empty["G2"]                      # no check output: the gates do not pass by default


def test_the_verdicts_follow_the_registered_wording():
    v = read_e82.verdicts(_frame(_good))
    assert all(v[k] for k in ("P1", "P2", "P3", "P4", "P5"))
    assert v["best_network"][2048][0] == "bigru" and v["ratio_2048"] == pytest.approx(3.0)

    def one_seed_loses(s, n, a):
        return 0.5 if (a == "tree_mixture" and s == 5 and n == 128) else _good(s, n, a)
    assert not read_e82.verdicts(_frame(one_seed_loses))["P1"]

    def energy_loses(s, n, a):
        return 0.07 if (a == "tree_energy" and n == 2048 and s == 0) else _good(s, n, a)
    assert not read_e82.verdicts(_frame(energy_loses))["P2"]

    def chain_fine(s, n, a):
        return 0.03 if a == "chain_mixture" else _good(s, n, a)
    assert not read_e82.verdicts(_frame(chain_fine))["P3"]

    def window_best(s, n, a):
        return 0.04 if a == "window" else _good(s, n, a)
    assert not read_e82.verdicts(_frame(window_best))["P4"]

    def small_ratio(s, n, a):
        return 0.04 if a == "tree_mixture" else _good(s, n, a)
    v2 = read_e82.verdicts(_frame(small_ratio))
    assert v2["ratio_2048"] == pytest.approx(1.5) and not v2["P5"]
    # a missing network row removes that network from "best", and a missing kernel row counts against
    assert not read_e82.verdicts(_frame(_good, missing={(2, 2048, "tree_mixture")}))["P1"]
    assert read_e82.verdicts(_frame(_good, missing={(2, 2048, "bigru")}))["best_network"][2048][0] == "transformer"
