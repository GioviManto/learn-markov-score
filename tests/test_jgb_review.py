"""E83-E87 (Jerome's review experiments, 19 Nov 2026): the drivers implement the registered designs, and the readers'
verdicts follow the registered wording in both directions on made-up tables."""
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
sys.path.insert(0, str(ROOT / "src"))


def test_e83_closed_form_floors_match_the_registered_calibration():
    import e83_fgn as e83
    cal = json.loads((ROOT / "experiments/registry/E83.json").read_text())["calibration_2026_11_19"]
    for H, f1, f2 in zip(cal["H"], cal["floor1"], cal["floor2"]):
        S = e83.fgn_cov(H)
        assert abs(e83.closed_form_floor(S, e83.first_order_cov(S)) - f1) < 2e-4, H
        assert abs(e83.closed_form_floor(S, e83.second_order_cov(S)) - f2) < 2e-4, H


def test_e83_white_noise_reference_is_the_scalar_posterior_mean():
    import e83_fgn as e83
    from markov_score.noising import alpha_delta
    S = e83.fgn_cov(0.5)
    assert np.allclose(S, np.eye(len(S)))
    X = np.random.default_rng(0).standard_normal((5, len(S)))
    al, de = alpha_delta(0.3)
    assert np.allclose(e83.gaussian_means(S, X, 0.3), al / (al ** 2 + de) * X)


def test_calcium_noise_density_is_normalised_and_centred():
    from markov_score.calcium import CalciumChain
    for g, p in ((0.9, 0.05), (0.95, 0.02)):
        c = CalciumChain(g, p)
        u = np.linspace(-3, 25, 280001)
        dens = np.exp(c.log_noise_density(u)); du = u[1] - u[0]
        assert abs(dens.sum() * du - 1) < 1e-6
        assert abs((u * dens).sum() * du) < 1e-5          # zero-mean noise keeps the chain centred
        assert c.rho == g


def test_e84_gate_runs_and_is_tight_on_the_quick_grid(tmp_path):
    import e84_calcium as e84
    cfg = dict(e84.SETTINGS, **e84.QUICK)
    e84.part_check(cfg, tmp_path)
    d = pd.read_csv(tmp_path / "check.csv")
    assert set(d.chain) == set(e84.CHAINS) and len(d) == 2 * 12


def test_e86_uses_the_frozen_recipes():
    import e02_capacity as e02
    import e56_kernel_families as e56
    import e86_em_large_n as e86
    assert e86.SETTINGS["em_checkpoints"] == e02.SETTINGS["em_checkpoints"]
    assert e86.SETTINGS["ladder"] == e56.LADDER and e86.SETTINGS["components"] == (8,)
    assert e86.SETTINGS["energy_fresh"] is True and e86.SETTINGS["sizes"] == (8192, 32768)


def test_e85_and_e87_networks_are_e03s_winners():
    import e85_field_nets as e85
    import e87_net_losses as e87
    p = ROOT / "outputs/E03/winners.json"
    if not p.exists():
        pytest.skip("E03 outputs not here")
    w = json.loads(p.read_text())
    for arch, conf in e85.NETS.items():
        assert conf["hp"] == w[arch]["hp"] and conf["lr"] == w[arch]["lr"]
    for arch, (hp, lr) in e87.WINNERS.items():
        assert hp == w[arch]["hp"] and lr == w[arch]["lr"]


def _e83_table(first_scale=1.1, net=0.5, pair_scale=1.05):
    import read_e83
    cal = read_e83.calibration()
    rows = []
    for H in read_e83.HURST:
        f1, f2 = cal[H]["floor1"], cal[H]["floor2"]
        for s in read_e83.SEEDS:
            base = max(f1, 0.01)
            vals = {"floor1": f1, "floor2": f2, "first": base * first_scale, "pair": max(f2, 0.009) * pair_scale,
                    "mlp": net if H < 0.85 else 0.05, "window": net if H < 0.85 else 0.06}
            rows += [{"hurst": H, "seed": s, "n_chains": 2048, "arm": a, "risk": v} for a, v in vals.items()]
    return pd.DataFrame(rows), cal


def test_read_e83_verdicts_both_directions():
    import read_e83
    d, cal = _e83_table()
    assert read_e83.gates(d, cal)
    out = read_e83.predictions(d, cal)
    assert out["P1"] and out["P2"] and out["P3"] and out["P4"]
    d2, _ = _e83_table(first_scale=1.6)                    # first far above its floor: P2 falls
    assert not read_e83.predictions(d2, cal)["P2"]
    d3 = d[~((d.arm == "pair") & (d.hurst == 0.7) & (d.seed < 2))]   # two missing pair rows count against P4
    assert not read_e83.predictions(d3, cal)["P4"]


def test_read_e87_gate_and_memorization_both_directions():
    import read_e87
    rows, floors = [], []
    for s in read_e87.SEEDS:
        for n in read_e87.SIZES:
            floors.append({"seed": s, "n_chains": n, "arch": "oracle", "test_dsm": 0.30, "train_dsm": 0.30})
            floors.append({"seed": s, "n_chains": n, "arch": "energy_clean", "test_dsm": 0.301, "train_dsm": 0.301})
            for a in read_e87.ARCHS:
                for step in (250, 1000, 8000, 32000):
                    over = (0.2 if step == 1000 else 0.6) if n == 32 else 0.02
                    rows.append({"seed": s, "n_chains": n, "arch": a, "step": step, "test_dsm": 0.30 + over,
                                 "train_dsm": 0.30 + (0.05 if n == 32 else 0.019), "test_risk": np.sqrt(over)})
    c, f = pd.DataFrame(rows), pd.DataFrame(floors)
    assert read_e87.gate(c, f)
    out = read_e87.predictions(c, f)
    assert out["P1"] and out["P2"] and out["P3"] and out["P4"]
    c.loc[c.n_chains == 32, "test_dsm"] = 0.31            # no rise at small n: P1 falls
    assert not read_e87.predictions(c, f)["P1"]
