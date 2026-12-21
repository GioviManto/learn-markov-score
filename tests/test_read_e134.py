"""read_e134: exit status 0 when G1-G4 pass and 1 when any fails (tested by planting each failure), and the prediction
verdicts follow the registered thresholds."""
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import e134_turbulence as d  # noqa: E402

READER = ROOT / "tools" / "core" / "read_e134.py"


def _row(s, seed, arm, sampler, S2=1.0, F4=20.0, acf=0.3, **extra):
    ms = d.lags(d.SETTINGS, s, 2000 // s)
    j = lambda v: ";".join(str(v) for _ in ms)
    return dict(step=s, seed=seed, arm=arm, sampler=sampler, failed=0, sd_train=1.747, m=";".join(map(str, ms)),
                tau=";".join(str(m * s * d.DT_OVER_TAU) for m in ms), S2=j(S2), F4=j(F4), acf_abs=j(acf),
                val_nll=1.0, checkpoint=10, **extra)


def _rows(over=None):
    over = over or {}
    rows = []
    for s in (10, 20, 50):
        for seed in range(8):
            spec = {("data", "data"): {}, ("nk1", "chain"): dict(S2=0.6, acf=0.0), ("nk2", "chain"): dict(S2=1.3, acf=0.0),
                    ("boot1", "chain"): dict(S2=0.6), ("boot2", "chain"): {}, ("boot3", "chain"): {},
                    ("ar1", "chain"): {}, ("ar2", "chain"): {}, ("nk1", "diffusion"): dict(S2=0.6),
                    ("nk2", "diffusion"): dict(S2=1.3), ("nk1w", "chain"): dict(S2=0.6),
                    ("nk1w", "diffusion"): dict(S2=0.6), ("nk1em", "chain"): dict(S2=0.6, F4=15.0 if s == 10 else 20.0),
                    ("nk1em", "diffusion"): dict(S2=0.6)}
            if s in (20, 50):
                spec.update({("nk2w", "chain"): dict(S2=1.3), ("nk2w", "diffusion"): dict(S2=1.3),
                             ("nk2em", "chain"): dict(S2=1.3), ("nk2em", "diffusion"): dict(S2=1.3)})
            for (arm, sampler), kw in spec.items():
                kw = {**kw, **over.get((arm, sampler), {})}
                rows.append(_row(s, seed, arm, sampler, **kw))
    return rows


def _run(tmp_path, rows):
    pd.DataFrame(rows).to_csv(tmp_path / "e134.csv", index=False)
    return subprocess.run([sys.executable, str(READER), "--outputs", str(tmp_path)], capture_output=True, text=True,
                          env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"})


def test_pass_and_verdicts(tmp_path):
    r = _run(tmp_path, _rows())
    assert r.returncode == 0, r.stdout + r.stderr
    assert "P2 CONFIRMED" in r.stdout and "P3 CONFIRMED" in r.stdout and "P4 CONFIRMED" in r.stdout
    assert "P1 CONFIRMED" in r.stdout and "P5 CONFIRMED" in r.stdout
    for k in ("P9", "P10", "P11", "P12", "P13", "P14", "P15"):
        assert f"{k} CONFIRMED" in r.stdout, r.stdout


def test_missing_input(tmp_path):
    r = subprocess.run([sys.executable, str(READER), "--outputs", str(tmp_path)], capture_output=True, text=True,
                       env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"})
    assert r.returncode == 1


def test_g1_fails_on_sd(tmp_path):
    rows = _rows()
    for x in rows:
        if x["arm"] == "data" and x["seed"] == 3:
            x["sd_train"] = 1.9
    assert _run(tmp_path, rows).returncode == 1


def test_g2_fails_on_failed_fit(tmp_path):
    rows = _rows()
    rows = [x for x in rows if not (x["arm"] == "nk2" and x["seed"] == 0 and x["step"] == 20)]
    rows.append(dict(step=20, seed=0, arm="nk2", sampler="fit", failed=1))
    assert _run(tmp_path, rows).returncode == 1


def test_g3_fails_when_ceiling_moves(tmp_path):
    assert _run(tmp_path, _rows({("boot1", "chain"): dict(S2=0.95)})).returncode == 1


def test_g4_fails_on_missing_row(tmp_path):
    rows = [x for x in _rows() if not (x["arm"] == "boot3" and x["seed"] == 5 and x["step"] == 50)]
    assert _run(tmp_path, rows).returncode == 1


def test_predictions_falsify(tmp_path):
    r = _run(tmp_path, _rows({("nk1", "chain"): dict(S2=1.0, acf=0.3), ("nk1", "diffusion"): dict(S2=0.8)}))
    assert r.returncode == 0
    assert "P2 FALSIFIED" in r.stdout and "P4 FALSIFIED" in r.stdout and "P5 FALSIFIED" in r.stdout


def test_g2_fails_on_failed_em_fit(tmp_path):
    rows = [x for x in _rows() if not (x["arm"] == "nk1em" and x["seed"] == 2 and x["step"] == 10)]
    rows.append(dict(step=10, seed=2, arm="nk1em", sampler="fit", failed=1))
    assert _run(tmp_path, rows).returncode == 1


def test_g4_fails_on_missing_window_row(tmp_path):
    rows = [x for x in _rows() if not (x["arm"] == "nk1w" and x["sampler"] == "diffusion" and x["seed"] == 7)]
    assert _run(tmp_path, rows).returncode == 1


def test_em_predictions_falsify(tmp_path):
    rows = _rows()
    for x in rows:
        if x["arm"] == "nk1em" and x["sampler"] == "chain":
            x["S2"] = x["S2"].replace("0.6", "0.8")
            x["F4"] = x["F4"].replace("15.0", "20.0")
    r = _run(tmp_path, rows)
    assert r.returncode == 0
    for k in ("P9", "P10", "P11", "P12"):
        assert f"{k} FALSIFIED" in r.stdout, r.stdout


def test_pair_window_rows_needed_only_at_coarse_steps(tmp_path):
    rows = _rows()
    assert not any(x["arm"] in ("nk2w", "nk2em") and x["step"] == 10 for x in rows)
    assert _run(tmp_path, rows).returncode == 0
    rows = [x for x in rows if not (x["arm"] == "nk2em" and x["sampler"] == "diffusion" and x["step"] == 20
                                    and x["seed"] == 4)]
    assert _run(tmp_path, rows).returncode == 1


def test_g2_fails_on_failed_pair_em_fit(tmp_path):
    rows = [x for x in _rows() if not (x["arm"] == "nk2em" and x["seed"] == 1 and x["step"] == 50)]
    rows.append(dict(step=50, seed=1, arm="nk2em", sampler="fit", failed=1))
    assert _run(tmp_path, rows).returncode == 1


def test_pair_em_predictions_falsify(tmp_path):
    rows = _rows()
    for x in rows:
        if x["arm"] == "nk2em" and x["sampler"] == "chain":
            x["S2"] = x["S2"].replace("1.3", "1.7")
            x["F4"] = x["F4"].replace("20.0", "26.0")
    r = _run(tmp_path, rows)
    assert r.returncode == 0
    for k in ("P13", "P14", "P15"):
        assert f"{k} FALSIFIED" in r.stdout, r.stdout
