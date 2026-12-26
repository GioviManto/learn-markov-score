#!/usr/bin/env python
"""E149 — seconds per update of E147's networks, of an EM iteration and of BP, on one CPU thread.

E63's cells, imported, at n = 2048: only the network sizes (E147's S, M, L) and the batch (128; and 64 at size M, E63's
own setting) are new. The whole list runs three times. One worker, on a node with nothing else on it.

PREDECLARED in experiments/registry/E149.json (G1-G2, P1-P3, D1) before this file was written.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e63_compute as e63  # noqa: E402
import e147_paper_nets as e147  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells  # noqa: E402
from markov_score.utils import ensure_dir, write_csv, write_json  # noqa: E402

SETTINGS = dict(e63.SETTINGS, n=2048, repeats=3, nets=tuple(e147.SIZES), kernels=("em_bp", "energy", "clean_energy", "bp"),
                batches=(("S", 128), ("M", 128), ("L", 128), ("M", 64)))
QUICK = dict(e63.QUICK, n=32, repeats=2, nets=("mlp", "transformer"), batches=(("S", 8), ("M", 4)))


def _cell(args):
    cfg, rep, kind, arm, size, batch = args
    e63._threads(cfg["torch_threads"])
    n = int(cfg["n"])
    if kind == "net":
        _, lr, mode = e63.NETS[arm]
        saved = e63.NETS[arm]
        e63.NETS[arm] = (dict(e147.SIZES[arm][size]), lr, mode)
        try:
            rows = e63._net_cell(dict(cfg, batch_size=batch), arm, n)
        finally:
            e63.NETS[arm] = saved
    else:
        rows = {"em": e63._em_cell, "clean": e63._clean_cell}[kind](cfg, arm, n) if kind != "bp" else e63._bp_use_cell(cfg, n)
    return [dict(r, rep=rep, size=size, batch=batch) for r in rows]


def cells(cfg):
    kind = {"em_bp": "em", "energy": "em", "clean_energy": "clean", "bp": "bp"}
    one = [(kind[a], a, "", 0) for a in cfg["kernels"]] + [("net", a, s, int(b)) for a in cfg["nets"] for s, b in cfg["batches"]]
    return [(cfg, rep, *c) for rep in range(int(cfg["repeats"])) for c in one]


def main() -> None:
    parser = experiment_parser("e149_net_timing", "seconds per update of E147's networks, EM and BP, one CPU thread")
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    out = ensure_dir(args.output_dir)
    resolved = {"quick": args.quick, "overrides": args.set, **cfg}
    write_json(out / "params_all.json", {**resolved, **provenance(resolved)})
    write_csv(Path(out) / "timing.csv", run_cells(cells(cfg), _cell, 1, out, "timing.csv",
                                                  key=lambda c: f"r{c[1]}_{c[2]}_{c[3]}_{c[4]}_b{c[5]}"))


if __name__ == "__main__":
    main()
