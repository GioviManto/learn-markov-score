"""The reader of E155 on made-up rows: every gate and prediction works both ways."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools/core"), str(ROOT / "experiments")]
import e155_autocorr_correction as e155  # noqa: E402
import read_e155 as rd  # noqa: E402

FGN, REST = e155.cells(e155.SETTINGS, "fgn"), e155.cells(e155.SETTINGS, "rest")
TXT = lambda v: ";".join(f"{x:.8g}" for x in v)  # noqa: E731


def nets(scale=1.0):
    return pd.DataFrame([dict(hurst=H, seed=s, arm=a, lr=lr, excess=scale * v * lr * 1e3 / 1e3, val_excess=lr, test_bundle=f"b{H}{s}")
                         for H in e155.SETTINGS["hurst"] for s in range(8) for a, v in (("transformer", 1e-4), ("window", 2e-4), ("mlp", 1e-2)) for lr in (1.0, 2.0)])


def fgn(corr=5e-5, half=3e-5, gen=0.001, stored=1.0):
    rows = []
    for f, H, s, n in FGN:
        k = 2e-5 if H == 0.5 else 5e-4
        for a in rd.ARMS:
            v = {"kernel": k, "corr": half if H == .5 else corr, "power": 3e-5}.get(a, 1e-4)
            r = dict(family=f, key=H, seed=s, n=n, arm=a, value=v)
            if a == "kernel":
                r.update(replay=.05, frozen=.05 * stored if .4 <= H <= .6 else np.nan, test_bundle=f"b{H}{s}", reach=3, gap=TXT(np.zeros(7)), chain_acov=TXT(rd.acov(.5)))
            if a in ("kernel", "corr"):
                r["gen_acov"] = TXT(rd.acov(H) + (.01 if a == "kernel" else gen))
            rows.append(r)
    return pd.DataFrame(rows)


def rest(synth=1.01, cal=.9, hair=1.0):
    rows = []
    for f, k, s, n in REST:
        for a in rd.ARMS:
            v = 1.0 if a != "corr" else {"calcium": cal, "hairpin": hair}.get(f, synth)
            rows.append(dict(family=f, key=float(k), seed=s, n=n, arm=a, value=v, frozen=1.0 if a == "kernel" else np.nan, reach=1))
    return pd.DataFrame(rows)


def test_fgn_verdicts():
    ok, P = rd.read_fgn(fgn(), rd.networks_from(nets()))
    assert ok and all(P.values()) and set(P) == {"P1", "P2", "P3", "P4", "P8"}
    _, P = rd.read_fgn(fgn(corr=2e-4, half=5e-5, gen=.02), rd.networks_from(nets()))
    assert not any(P.values())
    bad = nets()
    bad.loc[bad.hurst == .3, "test_bundle"] = "x"
    assert not rd.read_fgn(fgn(), rd.networks_from(bad))[0]


def test_networks_take_the_lowest_validation_loss():
    n = rd.networks_from(nets())
    assert len(n) == 88 * 3 and (n.lr == 1.0).all()


def test_rest_verdicts():
    P = rd.read_rest(rest(), None)
    assert all(P.values()) and set(P) == {"P5", "P6", "P7"}
    assert not any(rd.read_rest(rest(1.3, 1.0, .95), None).values())


def test_rest_against_the_networks(capsys):
    c = pd.DataFrame([dict(family="synth", key="laplace", seed=s, n=32, arm=a, test=v) for s in range(8) for a, v in (("mlp", 5.0), ("transformer", 2.02))]
                     + [dict(family="calcium", key="7", seed=0, n=512, arm="bigru", test=.45), dict(family="hairpin", key="13.24", seed=0, n=16, arm="mlp", test=2.0)])
    rd.read_rest(rest(), c)
    t = capsys.readouterr().out
    assert "laplace n 32: 2.000  corr 8/8" in t and "calcium n 512: 0.500  corr 0/1" in t and "hairpin n 16: 2.000" in t


def test_gates():
    want = [(f, float(k), s, n) for f, k, s, n in FGN]
    assert rd.gates(fgn(), "fgn", want) and not rd.gates(fgn(stored=1.001), "fgn", want) and not rd.gates(fgn().iloc[1:], "fgn", want)
    want = [(f, float(k), s, n) for f, k, s, n in REST]
    assert rd.gates(rest(), "rest", want) and not rd.gates(rest(cal=np.nan), "rest", want)
