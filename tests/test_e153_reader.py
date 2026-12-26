"""The reader of E153 on made-up outputs: exit 0 when the repeat agrees with E106, 1 when it does not or a fit is missing, 2 without files."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools/core"))
import read_e153 as rd  # noqa: E402

OLD = REPO / "outputs"
pytestmark = pytest.mark.skipif(not (OLD / "hpc_E106_kern_2d/kernels.csv").exists(), reason="frozen outputs not on this machine")


def _run(tmp, spoil=None, nets=False):
    old, r, rows = rd.old_losses(OLD), np.random.default_rng(0), []
    for b in rd.BUDGETS:
        for (n, k), o in old.iterrows():
            f = 1 + 1e-5 * r.standard_normal() - (0.002 if b > 4000 and n >= 256 else 0)
            rows.append(dict(n=n, seed=k, budget=b, checkpoint=b, val=o.dsm_32 * f, val_curve="", rare=0.03, rare_train=0.03, failed=0,
                             dsm_32=o.dsm_32 * f, dsm_96=o.dsm_96 * f, grid_check=1e-4 if k == 0 else np.nan))
    d = pd.DataFrame(rows)
    if spoil == "repeat":
        d.loc[(d.budget == 4000) & (d.n == 1024), "dsm_32"] *= 1.01
    if spoil == "grid":
        d.loc[0, "grid_check"] = 0.01
    if spoil == "missing":
        d = d.iloc[:-1]
    new = tmp / "hpc_E153"
    new.mkdir()
    if spoil != "files":
        d.to_csv(new / "fits.csv", index=False)
    net = tmp / "chosen.csv"
    if nets:
        pd.DataFrame([dict(family="alanine", arm="transformer", n=n, seed=k, test=0.3) for n in rd.SIZES for k in rd.SEEDS]).to_csv(net, index=False)
    p = subprocess.run([sys.executable, "tools/core/read_e153.py", "--new", str(new), "--nets", str(net)], cwd=REPO, capture_output=True, text=True)
    assert "Traceback" not in p.stderr, p.stderr
    return p.returncode, p.stdout


def test_good_outputs_pass(tmp_path):
    code, out = _run(tmp_path, nets=True)
    assert code == 0 and out.count("PASS") == 3 and all(f"{p} CONFIRMED" in out for p in ("P1", "P2", "P3", "P4"))
    assert "changed by more than" not in out or "-0.2" in out
    assert len(pd.read_csv(tmp_path / "E153_read/chosen.csv")) == 40


@pytest.mark.parametrize("spoil,code,text", [("repeat", 1, "G1 FAIL"), ("grid", 1, "G2 FAIL"), ("missing", 1, "G3 FAIL"), ("files", 2, "missing")])
def test_bad_outputs_fail(tmp_path, spoil, code, text):
    got, out = _run(tmp_path, spoil)
    assert got == code and text in out


def test_ties_go_to_the_shorter_budget():
    d = pd.DataFrame(dict(n=16, seed=0, budget=[64000, 4000], val=0.3, failed=0))
    assert rd.choose(d).budget.iloc[0] == 4000
