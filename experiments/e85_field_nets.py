#!/usr/bin/env python
"""E85 — a transformer and a BiGRU on the Allen-Cahn field, trained by DSM on the clean sequences.

Jerome's pen note on the results figure (18 Nov): '+ transformer'. E58's network cell is reused IN PROCESS on the field
cell T0.3_h1_L32 (E33's bundles, seeds 0-7, n from 32 to 32768), with two more of E03's screened winners (written out
here so a cluster job does not need E03's outputs). Rows pair by seed with E58 (energy_h16, mlp, window) and E55.

Parts
-----
nets   seeds x sizes x (transformer, bigru) -> nets.csv, E58's columns

PREDECLARED in experiments/registry/E85.json (P1-P3, D1-D2) before this file was written.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e58_clean_kernel as e58  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, select_parts  # noqa: E402
from markov_score.utils import ensure_dir, write_json  # noqa: E402

CELL = "T0.3_h1_L32"
NETS = {"transformer": {"hp": {"d": 32, "heads": 4, "layers": 2}, "lr": 3e-3, "mode": "eps"},   # outputs/E03/winners.json
        "bigru": {"hp": {"hidden": 32}, "lr": 1e-3, "mode": "eps"}}
SETTINGS = dict(e58.SETTINGS, cells=(CELL,), net_archs=tuple(NETS), nets={**e58.SETTINGS["nets"], **NETS})
QUICK = dict(e58.QUICK, cells=(CELL,), net_archs=tuple(NETS), nets={**e58.SETTINGS["nets"], **NETS})


def main() -> None:
    parser = experiment_parser("e85_field_nets", "a transformer and a BiGRU on the Allen-Cahn field (clean DSM)")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"nets": ("transformer and BiGRU, standard DSM on the clean sequences", lambda c, o: e58.part_nets(c, o, w))}
    if args.list_parts:
        print("\n".join(parts)); return
    selected = select_parts(parts, args.only)
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected) if args.only else "all"
    resolved = {"quick": args.quick, "parts": list(selected), "overrides": args.set, **cfg}
    write_json(out / f"params_{tag}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(cfg, out)


if __name__ == "__main__":
    main()
