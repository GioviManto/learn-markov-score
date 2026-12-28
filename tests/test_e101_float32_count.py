"""tools/core/e101_float32_count: kernels rebuilt from theta, the training windows redrawn, losses counted."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e101_float32_count", ROOT / "tools" / "core" / "e101_float32_count.py")
fc = importlib.util.module_from_spec(spec)
sys.modules["e101_float32_count"] = fc
spec.loader.exec_module(fc)
CFG = {**fc.e101.SETTINGS, **fc.e101.QUICK}


def _text(k):
    return ";".join(f"{v:.10g}" for v in np.asarray(k.theta, float))


@pytest.mark.parametrize("arm", fc.ARMS)
def test_a_kernel_is_rebuilt_from_its_saved_parameters(arm):
    k = fc.e101.lat_init(CFG, arm, 0.3, 0.8, ("S90", 0, 32))
    b = fc.kernel_of(CFG, arm, fc.parse_theta(_text(k)))
    gc, wc, ga, wa = fc.e101._grids(CFG["arm_grid"], CFG["half_width"])
    np.testing.assert_allclose(b.log_kc(gc, wc), k.log_kc(gc, wc), atol=1e-6)
    np.testing.assert_allclose(b.log_ka(gc, ga, wa), k.log_ka(gc, ga, wa), atol=1e-6)


def test_wrong_parameters_are_refused():
    with pytest.raises(ValueError):
        fc.kernel_of(CFG, "latenergy", np.zeros(5))


def test_the_training_windows_are_those_of_the_fit(monkeypatch):
    seen = {}

    class Stop(Exception):
        pass

    def spy(k0, grids, groups, ladder, dtype):
        seen["g"] = groups
        raise Stop

    monkeypatch.setattr(fc.e101, "fit_latent2_em", spy)
    monkeypatch.setattr(fc.e101, "bundle", lambda *a: {})
    monkeypatch.setattr(fc.e101, "_bundle_hash", lambda b: "")
    with pytest.raises(Stop):
        fc.e101._syn_cell_body(CFG, "S90", 0, 32, "latmix", {})
    for (x, a, d), (y, b, e) in zip(seen["g"], fc.groups_of(CFG, "S90", 0, 32), strict=True):
        assert np.array_equal(x, y) and a == b and d == e


def test_a_lost_window_is_counted():
    k = fc.e101.lat_init(CFG, "latmix", 0.9, 0.05, ("S90", 0, 32))
    grids = fc.e101._grids(CFG["arm_grid"], CFG["half_width"])
    calm = np.zeros((3, 6))
    jump = calm.copy()
    jump[1, 3] = 13.0
    a, b = (fc.count(k, grids, [(X, 0.999, 0.0025)]) for X in (calm, jump))
    assert a["windows"] == b["windows"] == 3 and a["lost"] == 0 and b["lost"] == 1


def test_the_command_writes_the_table_and_reads_no_loss(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(fc.e101, "SETTINGS", CFG)
    rows = []
    for arm in fc.ARMS:
        k = fc.e101.lat_init(CFG, arm, 0.3, 0.8, ("S90", 0, 32))
        rows.append(dict(setting="S90", seed=0, n_chains=32, arm=arm, t=0.05, failed=0, theta=_text(k), stalled_at=-1, rejected=0,
                         risk_pooled="not to be read"))
    rows.append(dict(setting="S90", seed=0, n_chains=32, arm="pair", t=0.05, failed=0, theta="1", stalled_at=np.nan, rejected=np.nan))
    pd.DataFrame(rows).to_csv(tmp_path / "synth.csv", index=False)
    monkeypatch.setattr(fc, "ProcessPoolExecutor", _Serial)
    assert fc.main(["--dir", str(tmp_path)]) == 0
    t = pd.read_csv(tmp_path / "float32_count.csv")
    assert len(t) == 2 and (t.start_windows == 32).all() and (t.start_lost == t.selected_lost).all()
    assert "risk_pooled" not in t and "training windows lost" in capsys.readouterr().out


class _Serial:
    def __init__(self, *_):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    map = staticmethod(map)
