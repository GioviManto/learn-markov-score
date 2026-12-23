#!/usr/bin/env python
"""Read E140 (experiments/registry/E140.json): G1, P1-P4 and the error table. Exit status 1 if the gate fails.

    python tools/core/read_e140.py [--dir outputs/hpc_E140]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
N_KERNELS, N_TIMES, H = 8, 10, 16.0 / 400


def load(d: Path) -> pd.DataFrame:
    return pd.concat([pd.read_csv(d / f"local_grid_{x}.csv").assign(dev=x) for x in ("cuda", "cpu")], ignore_index=True)


def judge(df: pd.DataFrame) -> dict:
    gpu = df[df.dev == "cuda"].assign(error=lambda x: x.error.fillna(np.inf), setting=lambda x: x.method + x.points.astype(str))
    e = gpu.pivot_table(index=["kernel", "t"], columns="setting", values="error")
    t, lrn = e.index.get_level_values("t"), e.index.get_level_values("kernel").str.startswith("learned")
    ref = gpu.groupby(["kernel", "t"]).ref_error.max()
    v = {"G1": (len(e) == N_KERNELS * N_TIMES and bool((ref <= 1e-4).all()), f"{len(e)}/80 cells, largest error of the reference {ref.max():.1e}")}
    a = e.local65[(t <= 1e-3) & ~lrn]
    v["P1"] = (bool((a <= 1e-4).all()), f"true kernels, t <= 1e-3: largest error of 65 local points {a.max():.1e}")
    b = e.local65[(t <= 1e-2) & lrn]
    v["P2"] = (bool((b <= 1e-3).all()), f"learned kernels, t <= 1e-2: largest error of 65 local points {b.max():.1e}")
    r = np.sqrt(-np.expm1(-2 * t)) / np.exp(-t)
    sw = pd.Series(np.where(H <= r, e.global401, e.local65), index=e.index)
    v["P3"] = (bool((sw <= 1e-3).all()), f"401 shared points where they resolve the noise, else 65 local: largest error {sw.max():.1e} at {sw.idxmax()}")
    s = df[np.isclose(df.t, 1e-4) & df.kernel.str.startswith("learned")].assign(setting=lambda x: x.method + x.points.astype(str))
    s = s.pivot_table(index=["dev", "kernel"], columns="setting", values="ms_per_seq")
    q = s.local65 / s.global801
    v["P4"] = (len(q) == 8 and bool((q < 1).all()), f"time of 65 local points over 801 shared ones, learned kernels: {q.min():.2f} to {q.max():.2f} in {len(q)}/8 cases")
    v["_tables"] = dict(error=e, ms=s)
    return v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "outputs/hpc_E140"))
    v = judge(load(Path(ap.parse_args().dir)))
    pd.set_option("display.width", 200, "display.max_rows", 100, "display.float_format", "{:.1e}".format)
    for k, t in v.pop("_tables").items():
        print(f"\n{k}\n{t.to_string()}")
    print()
    for k, (ok, msg) in v.items():
        print(f"{k}: {('PASS' if ok else 'FAIL') if k[0] == 'G' else 'CONFIRMED' if ok else 'FALSIFIED'}  {msg}")
    return int(not v["G1"][0])


if __name__ == "__main__":
    raise SystemExit(main())
