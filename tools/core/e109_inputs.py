#!/usr/bin/env python
"""E109's frozen inputs: the paper's neural kernels of the hairpin (E98) and calcium (E96), copied verbatim.

The cluster deploy leaves out outputs/hpc_* (.gitattributes export-ignore), so a driver cannot read frozen fits from
there (the E92 trap). This script copies, for every (dataset, k, seed, n) of E109's real-data cells, the selected
checkpoint's theta and its frozen test DSM (mean over the twelve levels) from

    outputs/hpc_E98_kern/kernels.csv           arm energy, metric dsm, level -1
    outputs/hpc_E96_kern_{a,b}/kernels.csv     arm energy, metric dsm, level -1, neuron -1

into outputs/E109_inputs/kernels.csv, with the sha256 of every source file in outputs/E109_inputs/sources.json.
Strings are copied as they are (no float round trip), so theta is bit-identical to the frozen value.

    python tools/core/e109_inputs.py            # writes;   --check: verifies the copy against the sources
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "E109_inputs"
SOURCES = {"hairpin": ["outputs/hpc_E98_kern/kernels.csv"],
           "calcium": ["outputs/hpc_E96_kern_a/kernels.csv", "outputs/hpc_E96_kern_b/kernels.csv"]}
SIZES = {"hairpin": (16, 256), "calcium": (16, 512)}
SEEDS = {"hairpin": range(8), "calcium": range(4)}
HP = {"hairpin": {"hidden": 16, "half_width": 8.0, "grid_size": 401},
      "calcium": {"hidden": 16, "half_width": 14.0, "grid_size": 561}}
COLS = ["dataset", "k", "seed", "n", "arm", "checkpoint", "at_cap", "n_params", "hidden", "half_width", "grid_size",
        "frozen_dsm", "source", "theta"]

csv.field_size_limit(sys.maxsize)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def collect() -> tuple[list[dict], dict]:
    rows, shas = [], {}
    for ds, files in SOURCES.items():
        for f in files:
            p = ROOT / f
            shas[f] = _sha(p)
            with p.open(newline="") as fh:
                for r in csv.DictReader(fh):
                    if r["arm"] != "energy" or r["metric"] != "dsm" or float(r["level"]) != -1:
                        continue
                    if ds == "calcium" and int(r["neuron"]) != -1:
                        continue
                    seed, n = int(r["seed"]), int(r["n_req"])
                    if n not in SIZES[ds] or seed not in SEEDS[ds] or r.get("failed", "0") not in ("0", ""):
                        continue
                    rows.append({"dataset": ds, "k": int(r["dataset"]) if ds == "calcium" else 0, "seed": seed, "n": n,
                                 "arm": "energy", "checkpoint": r["checkpoint"], "at_cap": r["at_cap"],
                                 "n_params": r["n_params"], **HP[ds], "frozen_dsm": r["value"], "source": f,
                                 "theta": r["theta"]})
    rows.sort(key=lambda r: (r["dataset"], r["k"], r["seed"], r["n"]))
    keys = [(r["dataset"], r["k"], r["seed"], r["n"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise SystemExit("duplicate (dataset, k, seed, n) among the frozen kernels")
    want = len(SEEDS["hairpin"]) * 2 + 10 * len(SEEDS["calcium"]) * 2
    if len(rows) != want:
        raise SystemExit(f"expected {want} kernels, found {len(rows)}")
    return rows, shas


def main() -> None:
    rows, shas = collect()
    if "--check" in sys.argv:
        with (OUT / "kernels.csv").open(newline="") as fh:
            got = list(csv.DictReader(fh))
        same = len(got) == len(rows) and all(str(a[c]) == str(b[c]) for a, b in zip(got, rows) for c in COLS)
        src = json.loads((OUT / "sources.json").read_text()) == shas
        print(f"E109 inputs: {len(got)} kernels, copy identical: {same}, sources unchanged: {src}")
        raise SystemExit(0 if same and src else 1)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "kernels.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    (OUT / "sources.json").write_text(json.dumps(shas, indent=1) + "\n")
    print(f"wrote {len(rows)} kernels to {OUT / 'kernels.csv'}")


if __name__ == "__main__":
    main()
