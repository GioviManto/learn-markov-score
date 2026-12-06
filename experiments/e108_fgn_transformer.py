#!/usr/bin/env python
"""E108 — a transformer on E83's fractional Gaussian noise, for the paper's Figure 7.

E83 inherited E62's protocol, which has only the window CNN and the global MLP. This adds E03's screened transformer
(the configuration of E85 and E93) on E83's exact data: the same training chains, the same validation and test bundles,
the same seeds, n = 2048, trained and scored by E83's own cell function (e83_fgn._arm_cell -> e03._train_select).
Nothing about the data or the training recipe is defined here.

Parts
-----
arms   H x seeds -> arms.csv, E83's columns, one row per (H, seed, n, arm, t)

PREDECLARED in experiments/registry/E108.json (G1-G2, P1-P5, D1-D2) before this file was written.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e83_fgn as e83
from common import apply_overrides, experiment_parser, provenance, select_parts

from markov_score.utils import ensure_dir, write_json

# outputs/E03/winners.json, the configuration E85 and E93 use
TRANSFORMER = {"hp": {"d": 32, "heads": 4, "layers": 2}, "lr": 3e-3, "mode": "eps"}

SETTINGS = dict(e83.SETTINGS, sizes=(2048,), arms=("transformer",),
                nets={**e83.SETTINGS["nets"], "transformer": TRANSFORMER})
QUICK = dict(e83.QUICK, arms=("transformer",), nets={**e83.QUICK.get("nets", e83.SETTINGS["nets"]),
                                                     "transformer": TRANSFORMER})


def main() -> None:
    parser = experiment_parser("e108_fgn_transformer", "E03's transformer on E83's fractional Gaussian noise")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"arms": ("the transformer on fGn", lambda c, o: e83.part_arms(c, o, w))}
    if args.list_parts:
        print("\n".join(parts)); return
    selected = select_parts(parts, args.only)
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected) if args.only else "all"
    resolved = {"n_sites": e83.N_SITES, "t_schedule": list(e83.T_SCHEDULE), "quick": args.quick,
                "parts": list(selected), "overrides": args.set, **cfg}
    write_json(out / f"params_{tag}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(cfg, out)


if __name__ == "__main__":
    main()
