"""tools/core/read_e138.py: every gate is tested by its exit code, both ways (a clean fixture passes; one planted
defect per gate fails), and the predictions on a fixture whose answers are known, before any E138 output exists."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "core"))
import read_e138 as r  # noqa: E402


def _acf(rho, n=65):
    return ";".join(f"{rho ** k:.6f}" for k in range(n))


RHO = {"ref": 0.95, "base": 0.80, "base_kde": 0.82, "hybrid_bigru": 0.93, "hybrid_window": 0.90, "base_e131": 0.81}


def build(tmp: Path) -> Path:
    out = tmp / "outputs"
    o = out / "hpc_E138"
    for sub in ("samples", "arrays"):
        (o / sub).mkdir(parents=True)
    (out / "hpc_E131" / "samples").mkdir(parents=True)
    for d in ("hpc_E100", "hpc_E129", "hpc_E96_nets"):
        (out / d).mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows, e100, e129, e131, e96 = [], [], [], [], []
    for k in r.DATASETS:
        y = rng.standard_normal((2, 8)).astype(np.float32)
        np.save(o / "samples" / f"calcium_k{k}_s0_base_e131_t6.npy", y)
        np.save(out / "hpc_E131" / "samples" / f"calcium_k{k}_s0_direct_t6.npy", y)
        for s in r.SEEDS:
            base = {n: 0.2 + 0.001 * k + 0.0001 * s + (0.05 if n == 16 else 0.0) for n in (16, 512)}
            for n in (16, 512):
                e100.append(dict(family="calcium", key=k, seed=s, n=n, arm="base", test=base[n], checkpoint=np.nan))
                e100.append(dict(family="calcium", key=k, seed=s, n=n, arm="hybrid_bigru", test=0.9 * base[n],
                                 checkpoint=500 if n == 16 else 16000))
            e100.append(dict(family="calcium", key=k, seed=s, n=512, arm="hybrid_window", test=0.92 * base[512],
                             checkpoint=32000))
            e129.append(dict(family="calcium", kind="ref", k=k, seed=s, acf=_acf(RHO["ref"])))
            e131.append(dict(k=k, seed=s, fit="direct", sampler="chain", failed=0, acf=_acf(0.85)))
            e131.append(dict(k=k, seed=s, fit="direct", sampler="t6", failed=0, acf=_acf(0.84)))
            e96.append(dict(dataset=k, seed=s, n_req=16, arm="bigru", level=-1, metric="dsm", value=0.3, checkpoint=1000))
            arms = r.GEN_ARMS + (("base_e131",) if s == 0 else ())
            for a in arms:
                row = dict(part="gen", kind="run", k=k, seed=s, n=512, arm=a, failed=0, n_seq=64, seq_len=512,
                           acf=_acf(RHO[a]), var=1.0, between=0.1, wall=60.0,
                           test_dsm=base[512] * (0.9 if a.startswith("hybrid") else 1.0))
                if a.startswith("hybrid"):
                    row.update(test_ckpt0=base[512], checkpoint=16000)
                rows.append(row)
                if a != "base_e131":
                    np.save(o / "samples" / f"calcium_k{k}_s{s}_{a}_t6.npy", y)
            rows.append(dict(part="gen", kind="ref", k=k, seed=s, n=-1, arm="ref", failed=0, acf=_acf(RHO["ref"]),
                             var=1.0, between=0.12))
            for a in r.MEM_ARMS:
                lad = r.LADDER[a]
                sel = {"base": 0, "hybrid_bigru": 500, "bigru": 1000}[a]
                z = {}
                for st in lad:
                    late = st >= 64000
                    f_mem = {"base": 0.0, "hybrid_bigru": 0.02 if late else 0.0, "bigru": 0.3 if late else 0.0}[a]
                    kl = {"base": 0.1, "hybrid_bigru": 0.4 if late else 0.1, "bigru": 2.0 if late else 0.2}[a]
                    rows.append(dict(part="mem", kind="curve", k=k, seed=s, n=16, arm=a, step=st, failed=0,
                                     f_mem=f_mem, nn_kl=kl, med_ratio=1.0, val=0.3, train_dsm=0.25, n_gen=256))
                    for q in ("d1", "d2", "h1"):
                        z[f"ck{st}_{q}"] = np.ones(256, np.float32)
                np.savez(o / "arrays" / f"mem_k{k}_s{s}_n16_{a}.npz", **z)
                fit = dict(part="mem", kind="fit", k=k, seed=s, n=16, arm=a, failed=0, selected=sel, last=max(lad),
                           test_dsm=base[16] * (1.0 if a == "base" else 0.9), wall=60.0)
                if a == "hybrid_bigru":
                    fit["test_ckpt0"] = base[16]
                rows.append(fit)
    pd.DataFrame(rows).to_csv(o / "e138.csv", index=False)
    pd.DataFrame(e100).to_csv(out / "hpc_E100" / "e100.csv", index=False)
    pd.DataFrame(e129).to_csv(out / "hpc_E129" / "e129.csv", index=False)
    pd.DataFrame(e131).to_csv(out / "hpc_E131" / "e131.csv", index=False)
    pd.DataFrame(e96).to_csv(out / "hpc_E96_nets" / "nets.csv", index=False)
    return out


def run(out) -> int:
    return r.main(["--outputs", str(out)])


def edit(path: Path, fn):
    d = pd.read_csv(path, low_memory=False)
    fn(d)
    d.to_csv(path, index=False)


@pytest.fixture
def out(tmp_path):
    return build(tmp_path)


def test_clean_passes_and_predictions(out, capsys):
    assert run(out) == 0
    text = capsys.readouterr().out
    for p in ("P1", "P2", "P3", "P4", "P5", "P6", "P7"):
        line = next(x for x in text.splitlines() if x.strip().startswith(p + " "))
        assert "CONFIRMED" in line, line


def test_g1_base_off(out):
    edit(out / "hpc_E138" / "e138.csv", lambda d: d.__setitem__(
        "test_dsm", np.where((d.part == "mem") & (d.kind == "fit") & (d.arm == "base") & (d.k == 3) & (d.seed == 1),
                             d.test_dsm * (1 + 1e-7), d.test_dsm)))
    assert run(out) == 1


def test_g2_ckpt0_off(out):
    edit(out / "hpc_E138" / "e138.csv", lambda d: d.__setitem__(
        "test_ckpt0", np.where((d.arm == "hybrid_window") & (d.k == 5) & (d.seed == 2), d.test_ckpt0 * (1 + 1e-5),
                               d.test_ckpt0)))
    assert run(out) == 1


def test_g3_sample_off(out):
    p = out / "hpc_E138" / "samples" / "calcium_k4_s0_base_e131_t6.npy"
    np.save(p, np.load(p) + 1e-3)
    assert run(out) == 1


def test_g3_ref_off(out):
    edit(out / "hpc_E138" / "e138.csv", lambda d: d.__setitem__(
        "acf", np.where((d.kind == "ref") & (d.k == 2) & (d.seed == 3), _acf(0.951), d.acf)))
    assert run(out) == 1


def test_g4_missing_checkpoint(out):
    edit(out / "hpc_E138" / "e138.csv", lambda d: d.drop(
        d[(d.part == "mem") & (d.kind == "curve") & (d.arm == "bigru") & (d.k == 9) & (d.step == 64000)
          & (d.seed == 0)].index, inplace=True))
    assert run(out) == 1


def test_g4_failed_cell(out):
    edit(out / "hpc_E138" / "e138.csv", lambda d: d.__setitem__(
        "failed", np.where((d.part == "gen") & (d.arm == "base_kde") & (d.k == 1) & (d.seed == 0), 1, d.failed)))
    assert run(out) == 1


def test_g4_missing_array(out):
    (out / "hpc_E138" / "arrays" / "mem_k6_s1_n16_hybrid_bigru.npz").unlink()
    assert run(out) == 1


def test_missing_input(out):
    (out / "hpc_E96_nets" / "nets.csv").unlink()
    with pytest.raises(SystemExit) as e:
        run(out)
    assert e.value.code == 1


def test_predictions_can_fail(out, capsys):
    edit(out / "hpc_E138" / "e138.csv", lambda d: d.__setitem__(
        "acf", np.where((d.part == "gen") & (d.arm == "hybrid_bigru"), _acf(0.5), d.acf)))
    assert run(out) == 0
    text = capsys.readouterr().out
    p1 = next(x for x in text.splitlines() if x.strip().startswith("P1 "))
    p7 = next(x for x in text.splitlines() if x.strip().startswith("P7 "))
    assert "FALSIFIED" in p1 and "FALSIFIED" in p7
