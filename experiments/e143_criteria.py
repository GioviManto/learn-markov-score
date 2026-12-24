#!/usr/bin/env python
"""E143 -- with noisy training sequences only, what should choose the kernel?

gridbp.fit_auto on seeds that E139 to E142 did not use, with three criteria read from the same five-fold fits: the evidence of the held-out
sequences, the denoising loss after noising them once more, and the evidence of those noisier copies. Everything else (grid, family,
size, number of EM steps) follows from the criterion. The comparison arms, which use 256 validation sequences, are E139's stacks on the
same problems:

    python experiments/e139_kernel_choice.py --out outputs/E143 --plan fresh --device cuda
    python experiments/e143_criteria.py --out outputs/E143 --device cuda

E144 repeats the ten problems whose grid did not cover their training data, after the repair of that rule:

    python experiments/e143_criteria.py --out outputs/E144 --plan uncovered --device cuda

One JSON per problem; workers share the folder, and a problem stopped by a time limit is continued from its checkpoint.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adaptive_data as ad  # noqa: E402
import e139_kernel_choice as e139  # noqa: E402
from gridbp import auto, em, grids  # noqa: E402
from gridbp.checkpoint import Checkpoint, OutOfTime  # noqa: E402

WATCH = ("evidence", "denoising", "noisy evidence")
PROBLEMS = sorted(e139.FRESH, key=lambda c: (c[2], c[1]))           # small ones first; the seeds of a cell spread over the workers
# E144: the problems of E143 whose grid left out a training value that stands clear of its noise (grids.data_half_width before 24 Dec 2026)
UNCOVERED = [('calcium7', 6, 16), ('calcium7', 7, 16), ('calcium7', 7, 128), ('calcium7', 4, 512),
             ('calcium7', 5, 512), ('calcium8', 4, 16), ('calcium8', 4, 128), ('calcium8', 7, 128),
             ('calcium8', 4, 512), ('calcium8', 5, 512)]
PLANS = {"all": PROBLEMS, "uncovered": sorted(UNCOVERED, key=lambda c: (-c[2], c[1]))}      # E144 fits its ten at once: the long ones first


def run(cell, a, device, budget, keep):
    prob = ad.problem(*cell, **(dict(n_val=8, n_test=32) if a.quick else {}))
    kw = dict(ladder=(10, 40), candidates=("mixture1", "mixture4", "tilt4x16"), folds=2) if a.quick else dict(candidates=e139.FRESH_FAMILIES)
    A, N = ad.reference_grid(cell[0])
    best = e139.exact_predictions(cell[0], prob, device, budget)
    rows, seen = [], {}
    for c in WATCH:
        m = auto.fit_auto(prob.X, prob.alpha, prob.var, stationary=prob.stationary, device=str(device), budget=budget, seed=prob.seed,
                          criterion=c, watch=WATCH, levels=ad.LEVELS, checkpoint=keep, **kw)
        ch, same = m.report["chosen"], (m.grid.n, m.report["chosen"]["family"], m.report["chosen"]["em_steps"])
        if same not in seen:
            own, r = m.grid_for(prob.test.Y, prob.test.alpha, prob.test.var), {}      # its own grid is the result; the paper's grid checks it
            for tag, G in (("own", own), ("ref", grids.uniform(A, N))):
                lk, g, w = m.log_kernel(G)
                s = em.score(lk, g, w, em.Laws([prob.stationary], g, w)(lk), [prob.test], budget, best=[best[0] if best else None])
                r.update({f"test_dsm_{tag}": float(s["dsm"][0]), f"test_ev_{tag}": float(s["ev"][0]), f"excess_{tag}": float(s["excess"][0])})
            seen[same] = dict(r, test_half_width=own.half_width, test_points=own.n)
        rows.append(dict(dataset=cell[0], seed=cell[1], n=cell[2], n_train=len(prob.X), criterion=c, family=ch["family"], em_steps=ch["em_steps"],
                         points=m.grid.n, half_width=m.grid.half_width, settled=m.report["grid_settled"], report=m.report, **seen[same]))
    return dict(rows=rows, seconds=keep.spent())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan", default="all", choices=PLANS, help="all: E143; uncovered: E144")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--datasets", default="")
    ap.add_argument("--budget-gb", type=float, default=0.0)
    ap.add_argument("--max-hours", type=float, default=1e9)
    ap.add_argument("--stop-hours", type=float, default=1e9, help="save the problem under way and leave, for a later worker to go on with")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    dev = torch.device(a.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda, but no CUDA device is visible: refusing to run on the CPU")
    budget = a.budget_gb * 2 ** 30 or (0.5 * torch.cuda.mem_get_info(dev)[0] if dev.type == "cuda" else 2.0 ** 30)
    out = Path(a.out) / "problems"
    out.mkdir(parents=True, exist_ok=True)
    (out.parent / f"params_auto_{e139.WORKER}.json").write_text(json.dumps(dict(
        vars(a), torch=torch.__version__, candidates=e139.FRESH_FAMILIES, ladder=auto.LADDER, watch=WATCH, tolerance=auto.TOLERANCE,
        device_name=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"), indent=1))
    t0, failed = time.time(), 0
    for c in PLANS[a.plan]:
        if (a.datasets and c[0] not in a.datasets.split(",")) or (a.quick and (c[1] != e139.FRESH_SEEDS[c[0].startswith("calcium")][0] or c[2] > 32)):
            continue
        f = out / f"{c[0]}_s{c[1]}_n{c[2]}.json"
        if f.exists() or time.time() - t0 > 3600 * a.max_hours or not e139.claim(f.with_suffix(".lock")):
            continue
        keep = Checkpoint(f.with_suffix(".ckpt"), deadline=t0 + 3600 * a.stop_hours)
        try:
            r = run(c, a, dev, budget, keep)
        except OutOfTime as exc:
            f.with_suffix(".lock").unlink(missing_ok=True)
            print(f"{f.stem}: {exc}", flush=True)
            break
        except Exception as exc:                          # one problem failing must not end the worker; the exit code reports it
            f.with_suffix(".failed").write_text(repr(exc))
            f.with_suffix(".lock").unlink(missing_ok=True)
            print(f"FAILED {f.stem}: {exc!r}", flush=True)
            failed += 1
            continue
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(r))
        tmp.replace(f)
        f.with_suffix(".failed").unlink(missing_ok=True)
        keep.clear()
        print(f"{f.stem}: {r['seconds']:.0f} s, " + ", ".join(f"{x['criterion']} {x['family']} {x['points']} points" for x in r["rows"]), flush=True)
    if failed:
        raise SystemExit(f"{failed} failed")


if __name__ == "__main__":
    main()
