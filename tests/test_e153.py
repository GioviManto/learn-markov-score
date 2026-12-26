"""E153's driver on a tiny run with the real clips, and the device option of the 2-D kernel's fit."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
from markov_score import grid_nd as gn  # noqa: E402
import e106_real_chains as e106  # noqa: E402
import e153_alanine_budget as e153  # noqa: E402

DATA = next((d for d in (Path(os.environ.get("MSD_DATA_DIR", "/nowhere")), REPO.parent / "data-external", Path.home() / "msd-icml/data")
             if (d / e106.FILES["alanine"]).exists()), None)
needs_data = pytest.mark.skipif(DATA is None, reason="alanine clips not on this machine")
GPU = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None


@pytest.mark.skipif(GPU is None, reason="no GPU")
def test_the_gpu_fit_follows_the_cpu_fit():
    A = np.random.default_rng(0).standard_normal((64, 16, 2)).cumsum(1) * 0.3
    U, _ = gn.data_grid(A, 20)
    fc = gn.FitConfig(hidden=16, checkpoints=(20, 60), seed=3)
    (ker, a), (_, b) = gn.fit_clean(A, U, fc), gn.fit_clean(A, U, fc, device=GPU)
    for k in a:
        assert b[k][1]["loss"] == pytest.approx(a[k][1]["loss"], rel=1e-4)
        assert all(v.device.type == "cpu" for v in b[k][0].values())
        Ka, Kb = (np.exp(gn.log_matrix_of(ker, x[k][0])) for x in (a, b))                # the last bias cancels in the kernel
        assert np.abs(Ka - Kb).sum(1).max() < 1e-3


def test_the_list_of_fits():
    c = e153.cells(e153.SETTINGS)
    assert len(c) == 120 and len({e153._key(x) for x in c}) == 120
    assert c[0][3] == 64000                                                              # the longest first
    for k in ("sizes", "seeds", "hidden", "k_lr", "k_batch", "grid2", "n_val", "n_test", "rep_test", "grid_margin"):
        assert e153.SETTINGS[k] == e106.SETTINGS[k]


@needs_data
def test_short_budget_is_e106s_cell():
    """With one budget and E106's ladder, the chosen checkpoint, validation curve and test loss are E106's own."""
    small = dict(e153.QUICK, data_dir=str(DATA), bp_dtype="float64")
    cfg = {**e153.SETTINGS, **small, "checkpoints": (10, 20), "budgets": (20,)}
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        row = e153._cell(({**cfg, "_out": tmp}, 16, 0, 20))[0]
        z = np.load(Path(tmp) / "kernels/n16_s0_b20.npz")
        assert np.allclose(np.exp(z["logK"]).sum(1), 1, atol=1e-5) and int(z["checkpoint"]) == row["checkpoint"]
    old = pd.DataFrame(e106._kernel_cell_body(({**e106.SETTINGS, **{k: v for k, v in small.items() if k in e106.SETTINGS}, "k_ladder": (10, 20)},
                                               "alanine", 0, 16, "ours")))
    for L in (32, 96):
        o = old[(old.L == L) & (old.level == -1)]
        assert row["checkpoint"] == o.checkpoint.iloc[0] and row[f"dsm_{L}"] == pytest.approx(o.value.iloc[0], rel=1e-12)
    assert 0 <= row["rare"] <= 1 and row["grid_check"] >= 0


@needs_data
def test_quick_run_resumes(tmp_path):
    cmd = [sys.executable, "experiments/e153_alanine_budget.py", "--quick", "--output-dir", str(tmp_path), "--set", f"data_dir='{DATA}'"]
    env = {**os.environ, "PYTHONPATH": "src"}
    for _ in range(2):
        out = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr[-2000:]
    d = pd.read_csv(tmp_path / "fits.csv")
    assert "2 already on disk" in out.stdout and len(d) == 2 and d.failed.eq(0).all() and set(d.budget) == {20, 40}
