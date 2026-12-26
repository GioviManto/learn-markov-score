"""E145: the driver's reproducibility and DSM formula, and the reader's gates by exit status on a fixture.

The fixture takes the frozen E83 / E108 / E127 network rows as if they were E145's (three copies per cell, one per
learning rate), so a faithful output must exit 0 and each planted defect must exit 1.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
sys.path[:0] = [str(ROOT / "tools" / "core"), str(ROOT / "experiments")]
frozen = pytest.mark.skipif(not (OUT / "hpc_E83_h1" / "arms.csv").is_file() or not (OUT / "hpc_E127_h045").is_dir(),
                            reason="needs the frozen E83/E108/E127 outputs (not in the deploy tarball)")


@pytest.mark.parametrize("arm", ["window", "mlp", "transformer"])
def test_initial_weights_do_not_depend_on_what_ran_before(arm):
    import torch
    import e145_fgn_nets_at_best as d
    torch.seed()
    a = d.state_hash(d.build(arm, 7).state_dict())
    torch.randn(1000)
    assert d.state_hash(d.build(arm, 7).state_dict()) == a
    assert d.state_hash(d.build(arm, 8).state_dict()) != a


def test_a_cell_repeats_exactly_and_its_loss_is_e89s(tmp_path):
    import e145_fgn_nets_at_best as d
    import read_e127 as r127
    cfg = {**d.SETTINGS, **d.QUICK, "net_checkpoints": (5, 10), "n_val": 2048}
    cfg["n_test"] = 2048                      # E89 infers the number of test sites from the largest noise level
    a, b = (pd.DataFrame(d._cell((cfg, str(tmp_path / k), 0.45, 0, "window", 1e-3))) for k in "ab")
    assert a.weights_hash[0] == b.weights_hash[0] and a.excess[0] == b.excess[0]
    assert r127.dsm(a, "E145").excess[0] == pytest.approx(a.excess[0], rel=1e-9)


def _fixture(tmp: Path) -> Path:
    out = tmp / "outputs"
    out.mkdir()
    for d in [*OUT.glob("hpc_E83_h*"), *OUT.glob("hpc_E127_h*"), OUT / "hpc_E108", OUT / "E89"]:
        (out / d.name).symlink_to(d)
    rows = pd.concat([pd.read_csv(f) for p in ("hpc_E83_h*", "hpc_E108", "hpc_E127_h*") for f in sorted(OUT.glob(f"{p}/arms.csv"))],
                     ignore_index=True)
    rows = rows[(rows.n_chains == 2048) & rows.arm.isin(["window", "mlp", "transformer"])]
    new = pd.concat([rows.assign(lr=lr, val_excess=lr, excess=1e-3, init_hash="i", weights_hash="w", at_cap=0)
                     for lr in (3e-3, 1e-3, 3e-4)], ignore_index=True)
    for d, csv, x in (("hpc_E145", "nets.csv", new),
                      ("hpc_E145_check", "check.csv", new[np.isclose(new.hurst, 0.6) & (new.seed == 0) & (new.lr == 1e-3)])):
        (out / d).mkdir()
        x.to_csv(out / d / csv, index=False)
    return out


def _run(out: Path, csv: str = "", fn=None) -> int:
    import read_e145 as r
    if fn is not None:
        d = pd.read_csv(out / csv)
        fn(d).to_csv(out / csv, index=False)
    return r.main(["--outputs", str(out)])


@frozen
def test_reader_passes_on_a_faithful_fixture_and_selects_by_validation(tmp_path):
    out = _fixture(tmp_path)
    assert _run(out) == 0
    t = pd.read_csv(out / "E145_dsm" / "dsm.csv")
    assert len(t) == 11 * 8 * 3 and set(t.source) == {"E145"}


def test_reader_fails_without_outputs(tmp_path):
    assert _run(tmp_path) == 1


@frozen
@pytest.mark.parametrize("csv, defect", [
    ("hpc_E145/nets.csv", lambda d: d.assign(test_bundle=d.test_bundle.where(d.seed != 3, "0"))),               # G1
    ("hpc_E145_check/check.csv", lambda d: d.assign(init_hash=d.init_hash.where(d.arm != "mlp", "other"))),     # G2, start
    ("hpc_E145_check/check.csv", lambda d: d.assign(excess=d.excess * (1 + 1e-5))),                             # G2, loss
    ("hpc_E145_check/check.csv", lambda d: d[d.arm != "window"]),                                               # G2, missing
    ("hpc_E145/nets.csv", lambda d: d[~((d.seed == 5) & (d.arm == "window") & (d.lr == 3e-4))]),                # G3, missing
    ("hpc_E145/nets.csv", lambda d: d.assign(excess=d.excess.where(d.seed != 2))),                              # G3, not finite
])
def test_each_planted_defect_fails_its_gate(tmp_path, csv, defect):
    out = _fixture(tmp_path)
    assert _run(out, csv, defect) == 1
