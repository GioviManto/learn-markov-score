#!/usr/bin/env python
"""Merge the per-seed outputs of a standalone driver (hpc/seeds_submit.sh: outputs/<dir>/s<seed>/rows.csv) into the layout
tools/freeze.py expects: outputs/<dir>/rows.csv and outputs/<dir>/params_run.json with the deployment's commit.

    python tools/core/merge_seed_dirs.py hpc_E94_curves --seeds 0-15
    python tools/core/merge_seed_dirs.py hpc_E93_field_d32 --seeds 0-7

Coverage first: every expected seed folder must exist with a non-empty rows.csv, and the seeds found in the rows must be
exactly the expected ones; otherwise nothing is written. The commit comes from the deployment stamp outputs/<dir>/REVISION
(fetched with the outputs). An existing merged rows.csv is never overwritten with different bytes (a re-run is a new
artefact). Every source file is recorded with its SHA-256.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _seeds(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out_id")
    ap.add_argument("--seeds", required=True, help="e.g. 0-15 or 0-7")
    args = ap.parse_args()
    d = ROOT / "outputs" / args.out_id
    seeds = _seeds(args.seeds)
    rev = d / "REVISION"
    if not rev.is_file():
        raise SystemExit(f"{rev}: missing (fetch the deployment's REVISION with the outputs)")
    stamp = dict(line.split("=", 1) for line in rev.read_text().splitlines() if "=" in line)
    header, rows, sources = None, [], {}
    for s in seeds:
        f = d / f"s{s}" / "rows.csv"
        if not f.is_file() or f.stat().st_size == 0:
            raise SystemExit(f"coverage: {f} missing or empty; nothing written")
        with f.open() as fh:
            r = list(csv.reader(fh))
        if header is None:
            header = r[0]
        elif r[0] != header:
            raise SystemExit(f"{f}: header differs from the first seed's; nothing written")
        if len(r) < 2:
            raise SystemExit(f"coverage: {f} has no rows; nothing written")
        si = header.index("seed")
        found = {int(x[si]) for x in r[1:]}
        if found != {s}:
            raise SystemExit(f"coverage: {f} holds seeds {sorted(found)}, expected [{s}]; nothing written")
        rows += r[1:]
        sources[str(f.relative_to(ROOT))] = _sha(f)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    merged = d / "rows.csv"
    if merged.exists() and merged.read_text() != buf.getvalue():
        raise SystemExit(f"{merged} exists with different contents: a re-run is a new artefact, not an overwrite")
    merged.write_text(buf.getvalue())
    s0 = d / f"s{seeds[0]}" / "params.json"
    params = {"git_commit": stamp.get("commit", ""), "git_dirty": stamp.get("dirty", ""),
              "archive_sha256": stamp.get("archive_sha256", ""), "deployed_at": stamp.get("deployed_at", ""),
              "merged_by": "tools/core/merge_seed_dirs.py", "seeds": seeds, "n_rows": len(rows),
              "merged_from": sources, "driver_params": json.loads(s0.read_text()) if s0.is_file() else None}
    (d / "params_run.json").write_text(json.dumps(params, indent=1, default=str) + "\n")
    print(f"{args.out_id}: {len(rows)} rows from {len(seeds)} seeds -> rows.csv, params_run.json (commit {params['git_commit'][:7]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
