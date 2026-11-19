#!/usr/bin/env python
"""E86 — EM from noisy sequences at n = 8192 and 32768 on the Laplace chain.

Jerome's pen note (18 Nov): the EM curves of the results figure stop at n = 2048. This run extends them with the SAME
code as the frozen rows, imported, not copied:

    mixture   E02a's capacity cell (e02_capacity._capacity_cell, C = 8): E03's bundles and corruption, the ladder to
              1200, selection on the validation bundle; writes E02a's schema (oracle rows included) to capacity.csv
    energy    E56's fit cell (e56_kernel_families._cell, width 16) with E61/E70's fresh-Adam-state rule; writes E56's
              schema to kernels.csv

Parts
-----
mixture   seeds x sizes -> capacity.csv
energy    seeds x sizes -> kernels.csv

PREDECLARED in experiments/registry/E86.json (P1-P3, D1-D3) before this file was written.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e02_capacity as e02  # noqa: E402
import e56_kernel_families as e56  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score.utils import ensure_dir, write_csv, write_json  # noqa: E402

ENERGY_WIDTH = 16
SETTINGS = {**e02.SETTINGS, **e56.SETTINGS}
SETTINGS.update(seeds=tuple(range(8)), sizes=(8192, 32768), components=(8,), energy_fresh=True, device="cpu")
QUICK = {**e02.QUICK, **e56.QUICK}
QUICK.update(components=(8,), energy_fresh=True, device="cpu")


def _mixture_cell(args):
    cfg, seed, n = args
    return e02._capacity_cell((cfg, seed, n))


def part_mixture(cfg, out, workers):
    cells = [(cfg, s, n) for n in sorted(cfg["sizes"], reverse=True) for s in cfg["seeds"]]
    write_csv(Path(out) / "capacity.csv", run_cells(cells, _mixture_cell, workers, out, "capacity.csv",
                                                    key=lambda c: f"s{c[1]}_n{c[2]}_mixture"))


def part_energy(cfg, out, workers):
    cells = [(cfg, s, n, "energy", ENERGY_WIDTH, "fit") for n in sorted(cfg["sizes"], reverse=True) for s in cfg["seeds"]]
    write_csv(Path(out) / "kernels.csv", run_cells(cells, e56._cell, workers, out, "kernels.csv",
                                                   key=lambda c: f"s{c[1]}_n{c[2]}_energy"))


def main() -> None:
    parser = experiment_parser("e86_em_large_n", "EM from noisy sequences at n = 8192 and 32768, Laplace chain")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"mixture": ("E02a's C = 8 mixture by EM", lambda c, o: part_mixture(c, o, w)),
             "energy": ("E56's neural kernel by EM", lambda c, o: part_energy(c, o, w))}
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
