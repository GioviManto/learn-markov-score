"""E123 data: the registered counts, windows that never straddle two molecules, E98's functions patched."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
e98 = pytest.importorskip("e98_hairpin")
_E98 = (e98.load, e98.train_pool, e98.blocks, e98.sig)
e123 = pytest.importorskip("e123_smfret")                  # importing it puts E123's functions into E98's module, for its own workers
e98.load, e98.train_pool, e98.blocks, e98.sig = _E98       # pytest imports every test file first: the hairpin tests need E98's own


@pytest.fixture(scope="module", autouse=True)
def _e123_functions():
    e123._patch()
    yield
    e98.load, e98.train_pool, e98.blocks, e98.sig = _E98


@pytest.fixture(scope="module")
def data():
    cfg = dict(e123.SETTINGS)
    if not (Path(cfg["data_dir"]) / e123.ZIP).exists():
        pytest.skip("smFRET zip not on this machine")
    return cfg, e123.load(cfg)


def test_counts_and_checksum(data):
    cfg, d = data
    assert d["sha"] == e123.SHA256
    assert (d["n_traces"], d["n_molecules"], d["n_frames"]) == (58, 53, 9918)
    lo, hi = cfg["sigma2_range"]
    assert lo <= d["sigma"] ** 2 <= hi


def test_windows_inside_molecules(data):
    cfg, d = data
    P = e123.train_pool(cfg, d)
    assert P.shape[1] == 32
    st = int(cfg["stride"])
    assert len(P) == sum(len(range(0, len(z) - 31, st)) for z in d["train"])
    B = e123.blocks(d["test"])
    assert len(B) == sum(len(z) // 32 for z in d["test"])
    assert np.array_equal(B[0], d["test"][0][:32])


def test_e98_patched():
    assert e123.e98.load is e123.load and e123.e98.train_pool is e123.train_pool
    assert e123.e98.blocks is e123.blocks and e123.e98.sig is e123.sig
