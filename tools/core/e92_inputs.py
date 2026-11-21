#!/usr/bin/env python
"""Ship E92's frozen kernel rows to the cluster (E92 amendment 1, 21 Nov 2026).

hpc/icml_deploy.sh ships `git archive HEAD`, and .gitattributes export-ignores outputs/hpc_*, so the frozen fits that
experiments/e92_memorization.py::frozen_kernels reads (hpc_E56_s*, hpc_E55_kern_T0.3_h1_L32, hpc_E58_kern_*) were absent
on the cluster and jobs 778938/778951 failed in their kernel cells. This tool copies, verbatim (the raw CSV lines, header
first, source order kept), every row those reads could select into outputs/E92_inputs/<same relative path>, which the
archive does ship. `_rows` in the driver falls back to that folder only when outputs/<pattern> matches nothing.

The check at the end rebuilds frozen_kernels(data, seed, n) from both trees for every (data, seed, n) of E92 and
requires identical arms, thetas and stored errors.
"""
from __future__ import annotations

import csv
import glob
import hashlib
import io
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
DEST = OUT / "E92_inputs"
FIELD = "T0.3_h1_L32"
SEEDS = (0, 1, 2, 3)

# pattern -> row filter (a superset of what frozen_kernels selects; it then applies its own selection unchanged)
FILTERS = {
    "hpc_E56_s*/kernels.csv": lambda d: (d.arm == "energy") & (d.failed == 0) & d.seed.isin(SEEDS),
    "hpc_E55_kern_T0.3_h1_L32/kernels.csv": lambda d: (d.selection == "risk") & d.seed.isin(SEEDS),
    "hpc_E58_kern_*/kernels.csv": lambda d: d.cell.isin(["laplace", FIELD]) & (d.arm == "energy_h16") & d.seed.isin(SEEDS),
}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def raw_records(text: str) -> list[str]:
    """The CSV records of `text` as raw strings (a quoted field may hold a newline, so split with the csv parser)."""
    lines = text.splitlines(keepends=True)
    reader = csv.reader(io.StringIO(text))
    out, start = [], 0
    for _ in reader:                       # reader.line_num: physical lines consumed so far
        out.append("".join(lines[start:reader.line_num]))
        start = reader.line_num
    return out


def ship() -> list[dict]:
    manifest = []
    for pattern, keep in FILTERS.items():
        files = sorted(glob.glob(str(OUT / pattern)))
        if not files:
            raise SystemExit(f"no frozen file matches outputs/{pattern}")
        for f in map(Path, files):
            text = f.read_text()
            recs = raw_records(text)
            d = pd.read_csv(f)
            if len(recs) - 1 != len(d):
                raise SystemExit(f"{f}: {len(recs) - 1} raw records but {len(d)} parsed rows")
            mask = keep(d).to_numpy()
            dst = DEST / f.relative_to(OUT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(recs[0] + "".join(r for r, m in zip(recs[1:], mask) if m))
            manifest.append(dict(source=str(f.relative_to(ROOT)), source_sha256=sha256(f), rows_source=len(d),
                                 copy=str(dst.relative_to(ROOT)), rows_copy=int(mask.sum()), copy_sha256=sha256(dst)))
            print(f"  {f.relative_to(OUT)}: {int(mask.sum())}/{len(d)} rows -> {dst.relative_to(ROOT)}")
    (DEST / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def check() -> None:
    """frozen_kernels from the full outputs/ tree and from the shipped copies alone: same arms, stored errors, kernels."""
    import numpy as np

    def same_kernel(u, v) -> bool:
        """Mixture: every parameter array equal; neural kernel: the parameter vector (theta) and the hidden width."""
        if type(u) is not type(v):
            return False
        if hasattr(u, "hidden"):
            return u.hidden == v.hidden and np.array_equal(np.asarray(u.theta), np.asarray(v.theta))
        return all(np.array_equal(np.asarray(getattr(u, k)), np.asarray(getattr(v, k))) for k in ("rho", "pi", "mu", "s2"))
    sys.path.insert(0, str(ROOT / "experiments"))
    sys.path.insert(0, str(ROOT / "src"))
    import tempfile

    import e92_memorization as e92

    # the deployed outputs/ tree: everything the archive ships (here only what frozen_kernels reads), no hpc_*
    view = Path(tempfile.mkdtemp(prefix="e92view")) / "outputs"
    view.mkdir()
    (view / "E02a").symlink_to(OUT / "E02a")
    (view / "E92_inputs").symlink_to(DEST)
    bad = 0
    for data in ("laplace", FIELD):
        for seed in SEEDS:
            for n in (32, 128, 512, 2048):
                a = e92.frozen_kernels(data, seed, n)
                e92.INPUT_ROOTS = (view, view / "E92_inputs")   # the cluster's view: no outputs/hpc_*
                try:
                    b = e92.frozen_kernels(data, seed, n)
                finally:
                    e92.INPUT_ROOTS = e92.DEFAULT_ROOTS
                same = ([x[0] for x in a] == [y[0] for y in b] and [x[2] for x in a] == [y[2] for y in b]
                        and all(same_kernel(x[1], y[1]) for x, y in zip(a, b))
                        and len(a) == (3 if data == "laplace" else 2))
                if not same:
                    bad += 1
                    print(f"  MISMATCH {data} s{seed} n{n}: {[x[0] for x in a]} vs {[y[0] for y in b]}")
    print(f"check: {bad} mismatching (data, seed, n) of 32 -> {'pass' if bad == 0 else 'FAIL'}")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    ship()
    check()
