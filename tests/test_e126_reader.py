"""E126's reader: every gate tested by its exit status, both ways, on a fixture built from E110's and E119's frozen
seed-0 samples (tiled to E126's sequence count, the same for every seed) and their frozen gen rows."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
sys.path.insert(0, str(ROOT / "tools" / "core"))

pytestmark = pytest.mark.skipif(not (OUT / "hpc_E110_hairpin").is_dir() or not (OUT / "hpc_E119_real").is_dir(),
                                reason="needs the frozen E110/E119 outputs (not in the deploy tarball)")


def _fixture(tmp: Path) -> Path:
    import read_e126 as r
    out = tmp / "outputs"
    out.mkdir()
    for d in sorted(OUT.glob("hpc_E110_*")) + sorted(OUT.glob("hpc_E119_*")):
        (out / d.name).symlink_to(d)
    new = out / "hpc_E126"
    (new / "samples").mkdir(parents=True)
    rows = []
    for ds in r.BIG:
        src = {e: r.frozen_sample(OUT, e, ds) for e in ("E110", "E119")}
        z = {}
        for arm in r.ARMS[ds] + ("reference",):
            e, key = r.SRC[arm]
            x = src[e][key]
            z[arm] = x if arm == "reference" else np.concatenate([x] * (r.M.get(ds, 64) // len(x)))
        for s in r.SEEDS[ds]:
            np.savez(new / "samples" / r.name(ds, s), **z)
    f = [pd.read_csv(p) for p in sorted(OUT.glob("hpc_E110_*/e110.csv")) + sorted(OUT.glob("hpc_E119_*/e119.csv"))]
    g = pd.concat(f, ignore_index=True)
    g = g[(g.kind == "gen") & (g.L == r.L)]
    g = g[g.apply(lambda x: x.n == r.BIG.get(x.dataset, -1) and x.arm in r.ARMS[x.dataset], axis=1)]
    g.drop_duplicates(["dataset", "k", "seed", "arm"], keep="last").to_csv(new / "e126.csv", index=False)
    return out


def test_reader_passes_on_a_faithful_fixture(tmp_path):
    import read_e126 as r
    assert r.main(["--outputs", str(_fixture(tmp_path))]) == 0


def test_reader_fails_without_outputs(tmp_path):
    import read_e126 as r
    (tmp_path / "empty").mkdir()
    assert r.main(["--outputs", str(tmp_path / "empty")]) == 1


def test_g1_fails_when_seed0_kernel_differs(tmp_path):
    import read_e126 as r
    out = _fixture(tmp_path)
    f = out / "hpc_E126" / "samples" / r.name("hairpin", 0)
    z = dict(np.load(f))
    z["kernel"] = z["kernel"] + 1e-6
    np.savez(f, **z)
    assert r.main(["--outputs", str(out)]) == 1


def test_g1_fails_when_a_network_differs_beyond_float32(tmp_path):
    import read_e126 as r
    out = _fixture(tmp_path)
    f = out / "hpc_E126" / "samples" / r.name("laplace", 0)
    z = dict(np.load(f))
    z["tfm_slide"] = z["tfm_slide"] + 1e-3
    np.savez(f, **z)
    assert r.main(["--outputs", str(out)]) == 1


def test_g2_fails_when_a_metric_differs(tmp_path):
    out = _fixture(tmp_path)
    import read_e126 as r
    p = out / "hpc_E126" / "e126.csv"
    d = pd.read_csv(p)
    i = d.index[(d.dataset == "calcium") & (d.seed == 2) & (d.arm == "kernel")][0]
    d.loc[i, "acf1_gen"] *= 1 + 1e-5
    d.to_csv(p, index=False)
    assert r.main(["--outputs", str(out)]) == 1


def test_g3_fails_on_a_missing_cell(tmp_path):
    import read_e126 as r
    out = _fixture(tmp_path)
    (out / "hpc_E126" / "samples" / r.name("field", 5)).unlink()
    assert r.main(["--outputs", str(out)]) == 1
