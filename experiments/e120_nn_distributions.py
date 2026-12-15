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

Part `dynamics` (amendment of 15 Dec, the user's request to follow Garnier-Brun et al.'s App. B.4 exactly): the same
cells, but 256 windows are generated at EVERY checkpoint of E117's ladder, so the nearest-neighbour divergence becomes a
curve over training (their Fig. 4a). The selected and the last checkpoint keep E117's generation tags, so their rows
must equal part `<dataset>`'s (G3). On laplace it also scores a perfect generator: 256 fresh windows of the true chain
against the same held-out windows (4 draws per seed; rows kind "floor", not "null", which pandas reads as missing), the
divergence's floor at this sample size. Its arrays go to arrays_dyn/.

    python experiments/e120_nn_distributions.py --quick --output-dir outputs/E120_quick --workers 2
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e117_memorization_dynamics as e117  # noqa: E402
import e109_generation_paper as e109  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from frozen_config import FROZEN  # noqa: E402
from markov_score.priors import LaplaceAR1  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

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


def _tag(ck, sel, last) -> str:
    return "selected" if ck == sel else ("last" if ck == last else f"ck{ck}")


def _task_dyn(args):
    """E117's task with generation at every checkpoint (E117's own functions; the selection rule is E117's)."""
    cfg, ds, n, seed, arm, out = args
    t0 = time.time()
    base = dict(dataset=ds, n=n, seed=seed, arm=arm)
    D = e117.data_of(cfg, ds, seed, n)
    try:
        cands, src_top = (e117.fit_kernel(cfg, ds, D, seed, n) if arm == "kernel"
                          else e117.train_net(cfg, ds, D, seed, n, arm))
    except FloatingPointError as e:
        return [dict(**base, kind="fit", failed=1, error=str(e))]
    fit_wall = time.time() - t0
    rows = []
    for ck, make in cands.items():
        try:
            tr, te, val, src = e117._scores(cfg, ds, D, arm, make())
        except FloatingPointError:
            tr = te = val = src = np.nan
        rows.append(dict(**base, kind="curve", step=ck, train_dsm=tr, test_dsm=te, gap=te - tr, rel_gap=(te - tr) / te,
                         val=val, source_test_dsm=src, failed=0))
    src_rows = [r for r in rows if r["step"] <= src_top and np.isfinite(r["val"])]
    sel = min(src_rows, key=lambda r: r["val"])["step"] if src_rows else None
    last = max(cands)
    ladder = np.geomspace(cfg["t_max"], cfg["t_min"], int(cfg["gen_steps"]) + 1)
    m = int(cfg["n_gen"])
    todo = [(ck, _tag(ck, sel, last)) for ck in sorted(cands)]
    if sel == last:
        todo.append((last, "last"))
    arrays = {}
    for ck, which in todo:
        try:                                     # reload the checkpoint: the networks share one module object
            G = e109.generate(e117.sampler_pm(ds, arm, cands[ck]())(m), (m, 32), ladder,
                              rng_for("e117-gen", ds, seed, n, arm, which))
        except FloatingPointError as e:
            rows.append(dict(**base, kind="mem", which=which, step=ck, failed=1, error=str(e)))
            continue
        a = nn_arrays(G, D["A"], D["H"])
        keep = ("d1", "d2", "h1") + (("G", "i1", "N1") if which in ("selected", "last") else ())
        arrays.update({f"{which}_{k}": a[k] for k in keep})
        arrays[f"{which}_step"] = np.array(ck)
        rows.append(dict(**base, kind="mem", which=which, step=ck, **_E117_METRICS(G, D["A"], D["H"], cfg["hist_bins"]),
                         failed=0))
    if ds == "laplace" and arm == "kernel":       # the perfect generator: fresh windows of the true chain
        prior = LaplaceAR1(FROZEN.rho)
        for k in range(4):
            r = rng_for("e120-floor", seed, n, k)
            Gn = np.stack([prior.sample(r, 32) for _ in range(m)])
            a = nn_arrays(Gn, D["A"], D["H"])
            arrays.update({f"floor{k}_d1": a["d1"], f"floor{k}_h1": a["h1"]})
            rows.append(dict(**base, kind="floor", which=f"floor{k}", **_E117_METRICS(Gn, D["A"], D["H"], cfg["hist_bins"]),
                             failed=0))
    np.savez_compressed(ensure_dir(Path(out) / "arrays_dyn") / f"{ds}_n{n}_s{seed}_{arm}.npz", **arrays)
    rows.append(dict(**base, kind="fit", selected=sel, last=last, source_top=src_top, fit_wall=fit_wall,
                     wall=time.time() - t0, failed=0))
    print(f"  [E120 dyn] {ds} n={n} s={seed} {arm:11s} selected {sel}, {len(todo)} checkpoints generated: "
          + " ".join(f"{r['step']}:{r.get('nn_kl', np.nan):.2f}" for r in rows if r["kind"] == "mem")
          + f" ({time.time() - t0:.0f} s)", flush=True)
    return rows


def part_dyn(cfg, out, workers, ds):
    tasks = [(cfg, ds, n, s, a, str(out)) for (_, _, n, s, a) in e117._tasks(cfg, ds)]
    rows = run_cells(tasks, _task_dyn, workers, out, f"{ds}_dyn.csv", key=lambda c: f"{c[1]}_n{c[2]}_s{c[3]}_{c[4]}")
    write_csv(Path(out) / f"{ds}_dyn.csv", rows)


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
    parts.update({f"{ds}_dyn": (f"{ds}: generation at every checkpoint (B.4)", lambda c, o, ds=ds: part_dyn(c, o, w, ds))
                  for ds in ("laplace", "hairpin")})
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
