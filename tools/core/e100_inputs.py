#!/usr/bin/env python
"""Build outputs/E100_inputs: E83's frozen first-order fGn kernels for E100's fGn family, outside outputs/hpc_*.

The cluster tarball leaves out outputs/hpc_*, so E100 cannot read E83's rows there. This copies, for H in 0.6, 0.7, 0.8
and every seed and n, the 'first' arm's fit row of E83 (theta, checkpoint, pooled test risk, bundle hashes):

    e83_first.csv   one row per (hurst, seed, n_chains)
    manifest.json   sha256 of the file and of the frozen files it came from

Hairpin and calcium kernels are already in outputs/E109_inputs/kernels.csv. Run once, locally; the result is committed.

    python tools/core/e100_inputs.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "E100_inputs"
SOURCES = ("hpc_E83_h1", "hpc_E83_h2", "hpc_E83_h3")
HURST = ("0.6", "0.7", "0.8")
KEEP = ("hurst", "seed", "n_chains", "checkpoint", "at_cap", "n_params", "risk_pooled", "val_bundle", "test_bundle",
        "theta")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    csv.field_size_limit(sys.maxsize)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, files = {}, {}
    for src in SOURCES:
        f = ROOT / "outputs" / src / "arms.csv"
        with f.open(newline="") as fh:
            for r in csv.DictReader(fh):
                if r["arm"] == "first" and r["hurst"] in HURST and r["failed"] in ("0", "0.0"):
                    key = (r["hurst"], r["seed"], r["n_chains"])
                    row = {**{k: r[k] for k in KEEP}, "source": f"outputs/{src}/arms.csv"}
                    if key in rows and rows[key]["theta"] != row["theta"]:
                        raise SystemExit(f"two different first kernels for {key}")
                    rows[key] = row
        files[f"source:{src}/arms.csv"] = {"sha256": sha(f)}
    if len(rows) != 3 * 8 * 2:
        raise SystemExit(f"expected 48 first kernels (3 H x 8 seeds x 2 n), found {len(rows)}")
    with (OUT / "e83_first.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(KEEP) + ["source"])
        w.writeheader()
        w.writerows(sorted(rows.values(), key=lambda r: (r["hurst"], int(r["n_chains"]), int(r["seed"]))))
    files["e83_first.csv"] = {"sha256": sha(OUT / "e83_first.csv")}
    (OUT / "manifest.json").write_text(json.dumps(files, indent=1) + "\n")
    print(f"wrote {len(rows)} rows to {OUT / 'e83_first.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
