"""E154: the old kernels through the new code give the frozen numbers, and the new kernels are the ones asked for."""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments")]
import e109_generation_paper as e109  # noqa: E402
import e126_generation_seeds as e126  # noqa: E402
import e154_kernel_figures as e154  # noqa: E402

E110 = sorted(glob.glob(str(ROOT / "outputs/hpc_E110_*/e110.csv")))
CFG = dict(e154.SETTINGS)
frozen = pytest.mark.skipif(not E110, reason="frozen outputs not on this machine")


def _e110(ds, n, L):
    d = pd.concat([pd.read_csv(f, low_memory=False) for f in E110])
    q = d[(d.dataset == ds) & (d.n == n) & (d.L == L) & (d.seed == 0) & (d.kind == "dsm") & (d.arm == "kernel")]
    assert len(q) == 1
    return float(q.dsm.iloc[0])


def _fake152(root: Path) -> Path:
    """E152's tables holding the old kernels, plus rows that must not be picked."""
    t = e126._fit_row(CFG, "laplace", 0, 0, 2048)
    base = dict(d=32, seed=0, arm="neural", failed=0, checkpoint=7, last=9, at_cap=0, n_params=337, dsm=0.5)
    good = {**base, "dataset": "laplace", "n": 2048, "theta": t["theta"]}
    pd.DataFrame([good, {**good, "d": 128, "theta": "0"}, {**good, "arm": "mixture", "theta": "0"}, {**good, "seed": 1, "theta": "0"}]).to_csv(root / "main.csv", index=False)
    for ds, k, n in (("hairpin", 0, 256), ("calcium", 7, 512)):
        r = e109.frozen_kernel(ds, k, 0, n)
        pd.DataFrame([{**base, "dataset": str(k) if k else ds, "n": n, "theta": r["theta"]}]).to_csv(root / f"{ds}.csv", index=False)
    return root


@frozen
@pytest.mark.parametrize("ds,k,n,L", [("laplace", 0, 2048, 32), ("laplace", 0, 2048, 512), ("hairpin", 0, 256, 128)])
def test_the_old_kernels_give_the_frozen_loss(ds, k, n, L):
    M, _ = e154.model(CFG, ds, k, 0, n, old=True)
    assert M["loss"](L)["dsm"] == pytest.approx(_e110(ds, n, L), rel=1e-6)


@frozen
def test_the_new_path_uses_the_table(tmp_path):
    cfg = dict(CFG, e152=str(_fake152(tmp_path)))
    M, info = e154.model(cfg, "laplace", 0, 0, 2048)
    assert info["checkpoint"] == 7 and M["loss"](32)["dsm"] == pytest.approx(_e110("laplace", 2048, 32), rel=1e-6)
    before = e109.frozen_kernel("hairpin", 0, 0, 256)
    M, _ = e154.model(cfg, "hairpin", 0, 0, 256)
    assert M["loss"](32)["dsm"] == pytest.approx(_e110("hairpin", 256, 32), rel=1e-6)
    assert e109.frozen_kernel("hairpin", 0, 0, 256) is before                       # the frozen inputs are put back
    with pytest.raises(KeyError):
        e154.new_row(cfg, "laplace", 0, 5, 2048)


def test_alanine_takes_the_lowest_validation_loss(tmp_path):
    (tmp_path / "kernels").mkdir()
    pd.DataFrame([dict(n=16, seed=0, budget=b, val=v, checkpoint=c, dsm_32=.3, failed=f)
                  for b, v, c, f in ((4000, .5, 250, 0), (16000, .4, 500, 0), (64000, .1, 1000, 1))]).to_csv(tmp_path / "fits.csv", index=False)
    for b, c in ((4000, 250), (16000, 500)):
        np.savez(tmp_path / "kernels" / f"n16_s0_b{b}.npz", checkpoint=c, U=np.zeros((4, 2)), logK=np.zeros((4, 4), np.float32), log_pi=np.zeros(4))
    cfg = dict(CFG, e153=str(tmp_path))
    assert e154.new_alanine(cfg, 0, 16)["budget"] == 16000
    assert e154.new_alanine(cfg, 0, 16, 4000)["budget"] == 4000
    np.savez(tmp_path / "kernels" / "n16_s0_b16000.npz", checkpoint=1, U=np.zeros((4, 2)), logK=np.zeros((4, 4)), log_pi=np.zeros(4))
    with pytest.raises(RuntimeError, match="not the row's checkpoint"):
        e154.new_alanine(cfg, 0, 16)


def test_the_cells():
    n = {p: len(e154.cells_for(CFG, "x", p)) for p in e154.PARTS}
    assert n == {"check": 5, "dsm": 64, "gen": 32, "cond": 28}


@frozen
def test_the_generated_sequences_start_as_in_e130():
    """Laplace starts from N(0, 1), the field from the kernel's own law, and nothing stays patched. The kernel's chain at
    seed 0 gives E130's frozen variance and correlation."""
    f = ROOT / "outputs/hpc_E130/gen.csv"
    if not f.exists():
        pytest.skip("E130 not on this machine")
    d, before = pd.read_csv(f), e109.stationary_log_density
    for ds, n in (("laplace", 2048), ("field", 2048), ("hairpin", 256)):
        M = e154.generator(CFG, ds, 0, 0, n, old=True)
        rows, keep = e154._gen_rows(CFG, dict(dataset=ds, k=0, seed=0, n=n), M, ("kernel_chain",))
        o = d[(d.dataset == ds) & (d.seed == 0) & (d.arm == "kernel_chain")].iloc[0]
        for c in ("var_gen", "acf1_gen", "edge_frac", "var_ref"):
            assert rows[0][c] == pytest.approx(o[c], rel=1e-9), (ds, c)
        assert keep["kernel_chain"].shape == (64, 512)
    assert e109.stationary_log_density is before
