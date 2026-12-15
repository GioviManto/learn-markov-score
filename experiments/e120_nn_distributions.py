#!/usr/bin/env python
"""E120 — the full nearest-neighbour distributions behind E117's memorization numbers (Jerome, 15 Dec 2026).

E117 stored, per checkpoint, only summaries of the distance from a generated window to its nearest training window
(f_mem, the median ratio, the nearest-neighbour divergence nn_kl). Jerome asked for the distribution itself, over the
generated windows, against the same distribution for new data, as in Garnier-Brun et al. (2026, Fig. 1c and B.4).

This driver re-runs E117's own task (imported, not copied) on the cells of the paper's memorization figure: laplace at
n = 32 and hairpin at n = 16, seeds 0-3, all four arms. It wraps E117's mem_metrics so that, besides E117's row, it keeps
for each checkpoint (selected, last):

    d1, d2   distance from each generated window to its nearest and second-nearest training window
    h1       distance from each held-out window to its nearest training window
    G, i1, N1  the generated windows, the index of their nearest training window and that window

in arrays/<cell>.npz. The rows are E117's, so G1 (registry E120.json) checks them against E117's frozen rows.

    python experiments/e120_nn_distributions.py --quick --output-dir outputs/E120_quick --workers 2
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e117_memorization_dynamics as e117  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score.utils import ensure_dir, write_csv, write_json  # noqa: E402

SETTINGS = dict(e117.SETTINGS, sizes={"laplace": (32,), "hairpin": (16,)})
QUICK = dict(e117.QUICK)
_E117_METRICS = e117.mem_metrics


def nn_arrays(G, A, H) -> dict:
    """Per-window distances behind E117's mem_metrics (same flattening, same nn_two)."""
    G, A, H = (np.asarray(x, float).reshape(len(x), -1) for x in (G, A, H))
    d1, d2 = e117.nn_two(G, A)
    h1, _ = e117.nn_two(H, A)
    i1 = np.argmin((G * G).sum(1)[:, None] - 2.0 * G @ A.T + (A * A).sum(1)[None, :], axis=1)
    return dict(d1=d1, d2=d2, h1=h1, G=G.astype(np.float32), i1=i1, N1=A[i1].astype(np.float32))


def _task(args):
    cfg, ds, n, seed, arm, out = args
    kept = []

    def keep(G, A, H, bins=10):
        kept.append(nn_arrays(G, A, H))
        return _E117_METRICS(G, A, H, bins)

    e117.mem_metrics = keep                       # per worker process; E117's rows are unchanged
    try:
        rows = e117._task((cfg, ds, n, seed, arm))
    finally:
        e117.mem_metrics = _E117_METRICS
    mem = [r for r in rows if r["kind"] == "mem" and not r.get("failed")]
    assert len(mem) == len(kept), (len(mem), len(kept))
    arrays = {f"{r['which']}_{k}": v for r, a in zip(mem, kept) for k, v in a.items()}
    arrays.update({f"{r['which']}_step": np.array(r["step"]) for r in mem})
    path = ensure_dir(Path(out) / "arrays") / f"{ds}_n{n}_s{seed}_{arm}.npz"
    np.savez_compressed(path, **arrays)
    return rows


def part(cfg, out, workers, ds):
    tasks = [(cfg, ds, n, s, a, str(out)) for (_, _, n, s, a) in e117._tasks(cfg, ds)]
    rows = run_cells(tasks, _task, workers, out, f"{ds}.csv", key=lambda c: f"{c[1]}_n{c[2]}_s{c[3]}_{c[4]}")
    write_csv(Path(out) / f"{ds}.csv", rows)


def main() -> None:
    parser = experiment_parser("e120_nn_distributions", "nearest-neighbour distributions of E117's cells")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {ds: (f"{ds}: E117 cells with nearest-neighbour arrays", lambda c, o, ds=ds: part(c, o, w, ds))
             for ds in ("laplace", "hairpin")}
    if args.list_parts:
        print("\n".join(parts))
        return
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
