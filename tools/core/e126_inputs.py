#!/usr/bin/env python
"""Build outputs/E126_inputs: what E126 needs from frozen outputs, as verbatim copies outside outputs/hpc_*.

The cluster tarball leaves out outputs/hpc_* (.gitattributes export-ignore), so E126 cannot read E110's fit rows or
E119's MLPs there (the trap E92 and E119 hit). This copies:

    kernels.csv   E110's kernel fit rows for laplace and field (theta, checkpoint, n_params), every seed and n
    mlp/*.pt      E119's saved global MLPs at the largest n (1-D datasets), byte for byte
    manifest.json sha256 of every file and the frozen file it came from

E110's transformers and window CNNs are already in outputs/E119_inputs/models (E119's manifest); hairpin and calcium
kernels are in outputs/E109_inputs/kernels.csv. Run once, locally; the result is committed.

    python tools/core/e126_inputs.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "E126_inputs"
BIG = {"laplace": 2048, "field": 2048, "hairpin": 256, "calcium": 512}
FIT_SOURCES = ("hpc_E110_laplace", "hpc_E110_field", "hpc_E110_field_n2048")
MLP_SOURCES = ("hpc_E119_synth", "hpc_E119_real")
KEEP = ("dataset", "k", "seed", "n", "checkpoint", "at_cap", "n_params", "theta")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    csv.field_size_limit(sys.maxsize)
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "mlp").mkdir(parents=True)
    files = {}
    rows = []
    for src in FIT_SOURCES:
        f = ROOT / "outputs" / src / "e110.csv"
        with f.open(newline="") as fh:
            for r in csv.DictReader(fh):
                if r["kind"] == "fit" and r["arm"] == "kernel":
                    rows.append({**{k: r[k] for k in KEEP}, "source": f"outputs/{src}/e110.csv"})
        files[f"source:{src}/e110.csv"] = {"sha256": sha(f)}
    seen = {(r["dataset"], r["k"], r["seed"], r["n"]) for r in rows}
    if len(seen) != len(rows):
        raise SystemExit("duplicate kernel fit rows across the E110 folders")
    with (OUT / "kernels.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(KEEP) + ["source"])
        w.writeheader()
        w.writerows(rows)
    files["kernels.csv"] = {"sha256": sha(OUT / "kernels.csv")}
    for src in MLP_SOURCES:
        for f in sorted((ROOT / "outputs" / src / "models").glob("*.pt")):
            ds, n = f.stem.split("_")[0], int(f.stem.rsplit("_n", 1)[1])
            if BIG.get(ds) != n:
                continue
            shutil.copyfile(f, OUT / "mlp" / f.name)
            files[f"mlp/{f.name}"] = {"sha256": sha(OUT / "mlp" / f.name), "source": f"outputs/{src}/models/{f.name}",
                                      "source_sha256": sha(f)}
    (OUT / "manifest.json").write_text(json.dumps({"note": "built by tools/core/e126_inputs.py from frozen outputs",
                                                   "files": files}, indent=1) + "\n")
    print(f"wrote {OUT}: {len(rows)} kernel fit rows, {sum(k.startswith('mlp/') for k in files)} MLP files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
