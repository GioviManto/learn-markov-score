"""tools/core/read_e101.py on fixtures with known answers, before any E101 output exists: G1 by its exit code both ways,
each prediction can fail, a missing cell counts against, a missing input exits."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "core"))
import read_e101 as r  # noqa: E402

RISK = {"latmix": 0.05, "latenergy": 0.06, "pair": 0.08, "energy1": 0.12}


def build(tmp: Path, *, g1_err=1e-6, lat_dsm=0.30, lat_risk=0.05, pair_risk=0.08, real_second=0.40, real_first=0.40,
          t_lat=1e-3, drop=None, drop_real=None) -> Path:
    out = tmp / "outputs"
    d = out / "hpc_E101"
    d.mkdir(parents=True)
    syn = []
    for st in r.SETTINGS:
        for n in r.SYN_SIZES:
            for a in r.SYN_ARMS:
                for s in r.SEEDS:
                    if drop == (st, n, a, s):
                        continue
                    risk = {"latmix": lat_risk, "pair": pair_risk}.get(a, RISK[a])
                    syn.append(dict(setting=st, seed=s, n_chains=n, arm=a, risk_pooled=risk,
                                    dsm_mean=lat_dsm if a == "latmix" else 0.31, d=0.65, sec_per_iter=1.0,
                                    max_ll_drop=0.0, stalled_at=-1, rejected=0, failed=0))
        syn.append(dict(setting=st, seed=0, n_chains=0, arm="floor", risk_pooled=0.006, oracle_dsm=0.29, failed=0))
    pd.DataFrame(syn).to_csv(d / "synth.csv", index=False)
    real = []
    for ds in r.DATASETS:
        for n in r.REAL_SIZES:
            for a in r.REAL_ARMS:
                for s in r.SEEDS:
                    if drop_real == (ds, n, a, s):
                        continue
                    v = real_second if ds in r.SECOND else real_first
                    real.append(dict(dataset=ds, seed=s, n_req=n, arm=a, metric="dsm", level=-1, value=v, failed=0,
                                     max_ll_drop=0.0))
    pd.DataFrame(real).to_csv(d / "real.csv", index=False)
    pd.DataFrame([dict(setting=st, t=i, sq_err=g1_err, sq_ref=1.0, grid="401x141", ref_grid="561x201", failed=0)
                  for st in r.SETTINGS for i in range(12)]).to_csv(d / "check.csv", index=False)
    pd.DataFrame([dict(bp="latent2", grid="141x141", sec_per_chain_site=t_lat, failed=0),
                  dict(bp="pair", grid="141", sec_per_chain_site=1e-4, failed=0)]).to_csv(d / "timing.csv", index=False)

    def kern(arm, v):
        return pd.DataFrame([dict(dataset=ds, seed=s, n_req=n, arm=arm, metric="dsm", level=-1, value=v, failed=0)
                             for ds in r.DATASETS for s in r.SEEDS for n in r.REAL_SIZES])
    (out / "hpc_E97_kern_a").mkdir()
    kern("pair", 0.42).to_csv(out / "hpc_E97_kern_a" / "kernels.csv", index=False)
    for p, v in (("a", 0.40), ("b", 0.40)):
        (out / f"hpc_E96_kern_{p}").mkdir()
        kern("energy", v).to_csv(out / f"hpc_E96_kern_{p}" / "kernels.csv", index=False)
    return out


def run(out, capsys):
    code = r.main(["--outputs", str(out)])
    return code, capsys.readouterr().out


def test_clean_fixture_confirms_all(tmp_path, capsys):
    code, text = run(build(tmp_path), capsys)
    assert code == 0, text
    for p in ("P1", "P2", "P3", "P4", "P5"):
        assert f"{p}: CONFIRMED" in text, text
    assert "G3 coverage: synthetic 98/98, real 120/120" in text and "G2 latmix EM monotone" in text and "PASS" in text, text


def test_g1_fails_by_exit_code(tmp_path, capsys):
    code, text = run(build(tmp_path, g1_err=1e-3), capsys)
    assert code == 1 and "FAIL" in text


@pytest.mark.parametrize("kw,name", [(dict(lat_dsm=0.5), "P1"), (dict(lat_risk=0.09), "P1"), (dict(pair_risk=0.13), "P2"),
                                     (dict(real_second=0.43), "P3"), (dict(real_first=0.38), "P4"), (dict(t_lat=1e-2), "P5")])
def test_each_prediction_can_fail(tmp_path, capsys, kw, name):
    _, text = run(build(tmp_path, **kw), capsys)
    assert f"{name}: FALSIFIED" in text, text


def test_missing_cell_counts_against(tmp_path, capsys):
    code, text = run(build(tmp_path, drop=("S90", 512, "latmix", 1)), capsys)
    assert code == 0 and "synthetic 97/98" in text and "P1: FALSIFIED" in text, text


def test_missing_real_cell_counts_against(tmp_path, capsys):
    code, text = run(build(tmp_path, drop_real=(4, 256, "latmix", 2), real_second=0.41), capsys)
    assert "real 119/120" in text and "d4: latmix nan" in text and "P3: CONFIRMED" in text, text     # 2 of 3 still below
    _, text = run(build(tmp_path / "b", drop_real=(7, 256, "latmix", 0)), capsys)
    assert "P4: FALSIFIED" in text, text


def test_missing_input_exits(tmp_path):
    (tmp_path / "outputs" / "hpc_E101").mkdir(parents=True)
    with pytest.raises(SystemExit) as e:
        r.main(["--outputs", str(tmp_path / "outputs")])
    assert e.value.code == 1
