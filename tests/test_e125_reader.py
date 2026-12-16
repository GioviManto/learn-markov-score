"""tools/core/read_e125.py: every gate is tested by its exit code, both ways (a clean fixture passes; one planted
defect per gate fails), before any E125 output exists."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "core"))
import read_e125 as r  # noqa: E402

LEN = {"real01": 8192}


def _acf_str(rho, n=257):
    return ";".join(f"{rho ** k:.6f}" for k in range(n))


def _two_state(rng, m=4, L=400):
    s = (np.cumsum(rng.random((m, L)) < 0.05, axis=1) % 2).astype(float)
    return 2 * s - 1 + 0.1 * rng.standard_normal((m, L))


def build(tmp: Path) -> Path:
    out = tmp / "outputs"
    rng = np.random.default_rng(0)
    g1 = {"kernel_L2048": rng.standard_normal((2, 8)), "kernel_chain_L2048": rng.standard_normal((2, 8))}
    (out / "hpc_E110_hairpin" / "samples").mkdir(parents=True)
    np.savez(out / "hpc_E110_hairpin" / "samples" / "hairpin_k0_s0_n256.npz", **g1)
    (out / "hpc_E125" / "samples").mkdir(parents=True)
    np.savez(out / "hpc_E125" / "check_g1.npz", **g1)
    (out / "hpc_E98_kern").mkdir(parents=True)
    pd.DataFrame([dict(arm="energy", seed=0, n_req=256, level=-1, metric="dsm", value=0.2486, checkpoint=1200)]).to_csv(
        out / "hpc_E98_kern" / "kernels.csv", index=False)
    rows = []
    for dsn in r.DATASETS:
        for n in r.SIZES[dsn]:
            for s in r.SEEDS:
                for fit in r.FITS:
                    rows.append(dict(dataset=dsn, n=n, seed=s, fit=fit, kind="fit", failed=0, checkpoint=600))
                    for sampler in ("diffusion", "chain"):
                        rows.append(dict(dataset=dsn, n=n, seed=s, fit=fit, kind="gen", failed=0, sampler=sampler,
                                         n_seq=32, seq_len=LEN.get(dsn, 2048), var=1.0 if sampler == "chain" else 0.99,
                                         q30_low_mean=60.0, q30_high_mean=70.0, q30_low_cv=1.0, q30_high_cv=1.0,
                                         acf=_acf_str(0.97)))
    rows.append(dict(dataset="real", n=256, seed=0, fit="g5", kind="G5", failed=0, checkpoint=1200, test_dsm=0.2486))
    pd.DataFrame(rows).to_csv(out / "hpc_E125" / "e125.csv", index=False)
    td = ";".join(str(x) for x in rng.integers(20, 120, 30))
    check = [dict(kind="G1"), dict(kind="G2", ok=1, low_mean=60.1, low_expected=60.0, high_mean=75.2, high_expected=75.0),
             dict(kind="G4_post", ok=1),
             dict(kind="data", dataset="twin", part="train", sigma=0.41, sigma_gen=0.41),
             dict(kind="data", dataset="real", part="test", sigma=0.41, thresholds="-0.5,0.5;-0.8,0.8;-0.2,0.2",
                  q30_low_mean=60.0, q30_high_mean=70.0, q30_low_cv=1.0, q30_high_cv=1.0, acf=_acf_str(0.97),
                  q30_low_dwells=td, q30_high_dwells=td),
             dict(kind="data", dataset="real01", part="test", q30_low_mean=240.0, q30_high_mean=280.0, q30_low_cv=1.0,
                  q30_high_cv=1.0, acf=_acf_str(0.99, 1025)),
             dict(kind="truth", dataset="twin", part="truth", q30_low_mean=60.0, q30_high_mean=70.0, q30_low_cv=1.0,
                  q30_high_cv=1.0, acf=_acf_str(0.97))]
    for k, cv in (("knob000", 1.0), ("knob015", 1.2), ("knob030", 1.4), ("knob060", 2.0)):
        check.append(dict(kind="truth", dataset=k, part="truth", q30_low_mean=40.0, q30_high_mean=40.0, q30_low_cv=cv,
                          q30_high_cv=cv, acf=_acf_str(0.9)))
    check.append(dict(kind="truth_hidden", dataset="knob000", part="truth", acf=_acf_str(0.9, 17)))
    pd.DataFrame(check).to_csv(out / "hpc_E125" / "check.csv", index=False)
    for s in r.SEEDS:
        for fit in r.FITS:
            np.savez(out / "hpc_E125" / "samples" / f"real_n934_s{s}_{fit}.npz", diffusion=_two_state(rng),
                     chain=_two_state(rng))
    return out


def run(out) -> int:
    return r.main(["--outputs", str(out)])


def edit(path: Path, fn):
    d = pd.read_csv(path, low_memory=False)
    fn(d)
    d.to_csv(path, index=False)


def test_clean_fixture_passes(tmp_path):
    assert run(build(tmp_path)) == 0


def test_g1_fails_on_a_changed_sequence(tmp_path):
    out = build(tmp_path)
    z = dict(np.load(out / "hpc_E125" / "check_g1.npz"))
    z["kernel_L2048"] = z["kernel_L2048"] + 1e-6
    np.savez(out / "hpc_E125" / "check_g1.npz", **z)
    assert run(out) == 1


def test_g2_fails(tmp_path):
    out = build(tmp_path)
    edit(out / "hpc_E125" / "check.csv", lambda d: d.__setitem__("ok", np.where(d.kind == "G2", 0, d.ok)))
    assert run(out) == 1


def test_g3_fails_on_a_missing_sequence_set(tmp_path):
    out = build(tmp_path)
    p = out / "hpc_E125" / "e125.csv"
    d = pd.read_csv(p, low_memory=False)
    drop = d[(d.kind == "gen") & (d.dataset == "knob030") & (d.seed == 5) & (d.sampler == "chain")].index[:1]
    d.drop(drop).to_csv(p, index=False)
    assert run(out) == 1


def test_g3_fails_on_short_sequences(tmp_path):
    out = build(tmp_path)
    edit(out / "hpc_E125" / "e125.csv",
         lambda d: d.__setitem__("seq_len", np.where((d.kind == "gen") & (d.dataset == "real01"), 2048, d.seq_len)))
    assert run(out) == 1


def test_g4_fails_on_twin_sigma(tmp_path):
    out = build(tmp_path)
    edit(out / "hpc_E125" / "check.csv", lambda d: d.__setitem__("sigma", np.where(
        (d.kind == "data") & (d.dataset == "twin"), 0.50, d.sigma)))
    assert run(out) == 1


def test_g5_fails_on_checkpoint(tmp_path):
    out = build(tmp_path)
    edit(out / "hpc_E125" / "e125.csv", lambda d: d.__setitem__("checkpoint", np.where(d.kind == "G5", 800, d.checkpoint)))
    assert run(out) == 1


def test_g5_fails_on_dsm(tmp_path):
    out = build(tmp_path)
    edit(out / "hpc_E125" / "e125.csv", lambda d: d.__setitem__("test_dsm", np.where(
        d.kind == "G5", 0.2486 * (1 + 1e-5), d.test_dsm)))
    assert run(out) == 1


def test_g6_fails_when_the_knob_does_nothing(tmp_path):
    out = build(tmp_path)
    edit(out / "hpc_E125" / "check.csv", lambda d: d.__setitem__("q30_low_cv", np.where(
        (d.kind == "truth") & (d.dataset == "knob060"), 1.1, d.q30_low_cv)))
    assert run(out) == 1


def test_missing_input_fails(tmp_path):
    out = build(tmp_path)
    (out / "hpc_E98_kern" / "kernels.csv").unlink()
    assert run(out) == 1


def test_empty_outputs_fail(tmp_path):
    assert run(tmp_path) == 1


def test_r1_and_p2_read_the_clean_fixture(tmp_path, capsys):
    run(build(tmp_path))
    text = capsys.readouterr().out
    assert "R1 (decides the framing): Marc's effect NOT FOUND" in text
    assert "P2 Marc's question (real): CONFIRMED" in text
