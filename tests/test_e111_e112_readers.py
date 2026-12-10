"""E111 and E112 readers: verdict logic on constructed tables; E111's periodic chain and position features."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "core"))
import read_e111  # noqa: E402
import read_e112  # noqa: E402

from markov_score.nonstationary import NonstationaryLaplaceChain  # noqa: E402
from markov_score.site_energy_kernel import position_features  # noqa: E402


# ------------------------------------------------------------------------------------------------ E111

def _e111_rows():
    """A table on which every E111 prediction and G2 hold."""
    rows = []
    good = {"periodic8": "site_fourier", "drift10": "site_rel", "switch05": "site_rel"}
    for cell in read_e111.CHAINS:
        Ls = (32, 128) if cell in read_e111.EXTRAP else (32,)
        for s in read_e111.SEEDS:
            for L in Ls:
                base = dict(cell=cell, seed=s, n=2048, L=L)
                link = {"exact": 0.10, "oracle": 0.11, "shared_energy": 0.30, "site_rel": 0.30, "site_abs": 0.30,
                        "site_fourier": 0.30, **{a: 0.40 for a in read_e111.NETS}}
                if cell in good:
                    link[good[cell]] = 0.15
                if cell == "periodic8":
                    link["transformer_abs"] = 0.20 if L == 32 else 0.60
                for arm, v in link.items():
                    rows.append({**base, "arm": arm, "kind": "gen", "link_sw2": v, "pair_sw2": v, "var_err": 0.1,
                                 "corr_err": 0.1})
                exc = {"shared_energy": 0.01, "site_rel": 0.01, "site_abs": 0.01, "site_fourier": 0.01}
                if L == 128:
                    exc.update(site_rel=0.03, site_abs=0.03, site_fourier=0.011, shared_energy=0.0101)
                if cell == "periodic12":
                    exc["site_fourier"] = 0.005
                for arm, v in exc.items():
                    rows.append({**base, "arm": arm, "kind": "dsm", "excess": v})
    return pd.DataFrame(rows)


def test_e111_reader_confirms_a_table_built_to_confirm():
    d = _e111_rows()
    P = read_e111.predictions(d)
    assert all(P[k][0] for k in ("P1", "P2", "P3", "P4", "P5", "P6")), P
    assert all(v[2] for v in read_e111.g2(d).values())


def test_e111_missing_cell_counts_against():
    d = _e111_rows()
    d2 = d[~((d.cell == "periodic8") & (d.seed.isin([0, 1])) & (d.arm == "site_fourier") & (d.kind == "gen"))]
    assert read_e111.predictions(d2)["P1"][1]["periodic8"][1] == 6
    assert not read_e111.predictions(d2)["P1"][0]


def test_e111_g3_reads_the_bundle_checks():
    b = pd.DataFrame([dict(kind="test", cell=c, seed=0, L=L, ref_check_rel=v)
                      for c in ("periodic8", "periodic12") for L, v in ((32, 1e-5), (128, 2e-4))])
    g = read_e111.g3(b)
    assert g[("periodic8", 32)][1] and not g[("periodic8", 128)][1]


def test_periodic_chain_profile_has_the_registered_period():
    ch = NonstationaryLaplaceChain(schedule="periodic", delta=1.0, n_sites=64, period=8)
    rho, sd = ch.rho(), ch.sd()
    assert np.allclose(rho[:8], rho[8:16]) and np.allclose(sd[:8], sd[8:16])
    assert np.isclose(rho[2] - rho[0], ch.d_rho) and ch.name == "periodic8_d1"
    short = NonstationaryLaplaceChain(schedule="periodic", delta=1.0, n_sites=32, period=8)
    assert np.allclose(short.rho(), rho[:31]) and np.allclose(short.sd(), sd[:32])   # defined at any length


def test_position_features_extend_modes():
    rel = position_features("rel", 31)
    stretched = position_features("rel", 127, n_train=31, extend="stretch")
    continued = position_features("rel", 127, n_train=31, extend="continue")
    assert np.isclose(rel[:, 0].min(), -1) and np.isclose(rel[:, 0].max(), 1)
    assert np.isclose(stretched[:, 0].max(), 1) and np.isclose(stretched[:, 0].min(), -1)
    assert np.allclose(continued[:31], rel) and np.isclose(continued[-1, 0], 2 * 126 / 30 - 1)
    four = position_features("fourier", 127, n_freq=8)
    assert four.shape == (127, 16) and np.allclose(four[:31], position_features("fourier", 31, n_freq=8))
    assert np.allclose(four[64:], four[:63])                                       # period 64 in the link index


# ------------------------------------------------------------------------------------------------ E112

def _e112_rows():
    rows = []
    for ds in read_e112.DATASETS:
        k = read_e112.K.get(ds, 0)
        for n in read_e112.SIZES[ds]:
            for s in read_e112.SEEDS[ds]:
                base = dict(dataset=ds, k=k, seed=s, n=n)
                rows.append({**base, "kind": "fit", "arm": "kernel", "task": "", "kernel_check": 1e-12})
                rows.append({**base, "kind": "fit", "arm": "transformer", "task": "", "checkpoint": 1000, "val": 0.25})
                for task in ("forecast", "impute", "forecast_long"):
                    crps = {"kernel_cond": 0.30, "kernel_exact": 0.30, "kernel_replace": 0.40, "transformer_replace": 0.45}
                    cov = {"kernel_cond": 0.88, "kernel_exact": 0.88, "kernel_replace": 0.80, "transformer_replace": 0.70}
                    if ds in ("laplace", "field"):
                        crps.update(oracle=0.297, oracle_cond=0.298)
                        cov.update(oracle=0.88, oracle_cond=0.88)
                    for arm in crps:
                        rows.append({**base, "kind": "cond", "arm": arm, "task": task, "crps": crps[arm],
                                     "energy_score": crps[arm], "coverage": cov[arm]})
    return pd.DataFrame(rows)


def test_e112_reader_confirms_a_table_built_to_confirm():
    d = _e112_rows()
    P = read_e112.predictions(d)
    assert all(P[k][0] for k in ("P1", "P2", "P3", "P4", "P5")), P
    assert all(v[2] for v in read_e112.g2(d).values())


def test_e112_coverage_outside_band_falsifies_p5():
    d = _e112_rows()
    d.loc[(d.dataset == "field") & (d.arm == "kernel_cond") & (d.task == "impute"), "coverage"] = 0.95
    assert not read_e112.predictions(d)["P5"][0]


def test_e112_g1_matches_e109_fit_rows(monkeypatch):
    d = _e112_rows()
    ref = d[d.kind == "fit"].copy()
    monkeypatch.setattr(read_e112, "_load", lambda pattern, name: ref)
    assert all(v[2] for v in read_e112.g1(d).values())
    ref.loc[ref.arm == "transformer", "checkpoint"] = 2000
    assert not any(v[2] for v in read_e112.g1(d).values())


def test_rel_broadcast_path_equals_e68_path():
    import torch
    from markov_score.site_energy_kernel import SiteEnergyKernel
    k = SiteEnergyKernel.init(hidden=8, seed=0, half_width=8.0, n_links=31)
    g = torch.Generator().manual_seed(1)
    k = SiteEnergyKernel(**{**k.__dict__, "state": {n: torch.randn(v.shape, generator=g, dtype=v.dtype)
                                                    for n, v in k.state.items()}})
    grid = np.linspace(-8, 8, 41)
    with torch.no_grad():
        net = k._net()
        old = k._log_k(net, grid).numpy()
        new = k._log_k(net, grid, position_features("rel", 31)).numpy()
    assert np.max(np.abs(old - new)) < 1e-10
    assert np.allclose(k.log_transition_matrices(grid, 31, "stretch"), old)
    assert k.log_transition_matrices(grid, 127, "continue").shape == (127, 41, 41)
