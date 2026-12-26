#!/usr/bin/env python
"""E150 — the nearest-neighbour divergence at every checkpoint, networks with averaged weights (the memorization figure).

E120's part dynamics (imported, not copied: E117's data, networks, seeds and checkpoints, 256 windows generated at every
checkpoint), with E146's running average of the weights instead of the raw ones. Every generated window is kept.

Outputs: memo.csv (E120's rows: curve, mem, fit), arrays_dyn/<cell>.npz (E120's distances), gen/<cell>.npz (the windows,
one array per checkpoint: ck<step>, and last when the selected checkpoint is also the last).

PREDECLARED in experiments/registry/E150.json before this file was written.

    python experiments/e150_memorization_averaged.py --quick --output-dir outputs/E150_quick --workers 2
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e117_memorization_dynamics as e117  # noqa: E402
import e120_nn_distributions as e120  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells  # noqa: E402
from e146_nets_averaged import train_net_averaged  # noqa: E402

from markov_score.utils import ensure_dir, write_csv, write_json  # noqa: E402

SETTINGS = dict(e120.SETTINGS, nets=("transformer", "window", "mlp"), ema_decay=0.999)
QUICK = dict(e120.QUICK)


def _cell(args):
    from markov_score import nn_torch as nt
    cfg, ds, n, seed, arm, out = args
    kept, train, arrays = [], nt.train, e120.nn_arrays

    def keep(G, A, H):
        a = arrays(G, A, H)
        kept.append(a["G"])
        return a

    nt.train, e120.nn_arrays = train_net_averaged(cfg["ema_decay"]), keep          # per worker process
    try:
        rows = e120._task_dyn((cfg, ds, n, seed, arm, out))
    finally:
        nt.train, e120.nn_arrays = train, arrays
    mem = [r for r in rows if r["kind"] == "mem" and not r["failed"]]
    assert len(mem) == len(kept), (len(mem), len(kept))
    names = [f"ck{r['step']}" for r in mem]
    if len(set(names)) < len(names):                       # selected == last: E120 generates the last one twice
        names[-1] = "last"
    np.savez_compressed(ensure_dir(Path(out) / "gen") / f"{ds}_n{n}_s{seed}_{arm}.npz", **dict(zip(names, kept)))
    return rows


def main() -> None:
    parser = experiment_parser("e150_memorization_averaged", "divergence over training with averaged weights")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    out = ensure_dir(args.output_dir)
    resolved = {"quick": args.quick, "overrides": args.set, "t_schedule": list(e117.T_SCHEDULE), **cfg}
    write_json(out / "params_all.json", json.loads(json.dumps({**resolved, **provenance(resolved)}, default=str)))
    cells = [(cfg, ds, int(n), int(s), a, str(out)) for a in cfg["nets"] for ds, sizes in cfg["sizes"].items()
             for n in sizes for s in cfg["seeds"]]
    print(f"[memo] {len(cells)} cells", flush=True)
    write_csv(out / "memo.csv", run_cells(cells, _cell, args.workers, out, "memo.csv",
                                          key=lambda c: f"{c[1]}_n{c[2]}_s{c[3]}_{c[4]}"))


if __name__ == "__main__":
    main()
