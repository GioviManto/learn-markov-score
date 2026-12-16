#!/usr/bin/env python
"""E127 — fractional Gaussian noise near H = 1/2: Figure 5's arms at H = 0.35, 0.4, 0.45, 0.55 and 0.65.

Jerome asked (call of 16 Dec 2026) where around H = 1/2 the kernels keep their advantage. This runs E83's process,
protocol, data tags and arms (experiments/e83_fgn.py, imported, not copied) and E108's transformer at five more Hurst
indices, n = 2048 (Figure 5's n), seeds 0-7. Nothing about the data or the training recipes is defined here.

Parts
-----
arms    H x seeds x arms -> arms.csv, E83's columns, one row per (H, seed, n, arm, t)
check   H = 0.6, seed 0: first, window, mlp, transformer, the cells E83 and E108 already ran (gate G1) -> arms.csv

One job per H (``--set "hurst=(0.35,)"``) and one for the check, each with its own output folder.

PREDECLARED in experiments/registry/E127.json (G1-G3, P1-P4, D1-D2) before this file was written.

    python experiments/e127_fgn_near_half.py --quick --output-dir outputs/E127_quick --workers 2
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e83_fgn as e83  # noqa: E402
import e108_fgn_transformer as e108  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, select_parts  # noqa: E402

from markov_score.utils import ensure_dir, write_json  # noqa: E402

HURST = (0.35, 0.4, 0.45, 0.55, 0.65)
ARMS = ("pair", "first", "transformer", "window", "mlp", "floor1", "floor2")       # slowest first
CHECK = dict(hurst=(0.6,), seeds=(0,), arms=("first", "transformer", "window", "mlp"))

SETTINGS = dict(e108.SETTINGS, hurst=HURST, sizes=(2048,), arms=ARMS)
QUICK = dict(e108.QUICK, hurst=(0.45, 0.55), arms=ARMS)


def part_check(cfg, out, workers):
    e83.part_arms({**cfg, **CHECK}, out, workers)


def main() -> None:
    parser = experiment_parser("e127_fgn_near_half", "Figure 5's arms on fractional Gaussian noise near H = 1/2")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"arms": ("Figure 5's arms at the new H", lambda c, o: e83.part_arms(c, o, w)),
             "check": ("E83's and E108's cells at H = 0.6, seed 0 (gate G1)", lambda c, o: part_check(c, o, w))}
    if args.list_parts:
        print("\n".join(parts))
        return
    selected = select_parts(parts, args.only)
    if len(selected) > 1:                # both parts write arms.csv: one part per output folder
        raise SystemExit("run one part per output folder: --only arms or --only check")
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
