#!/usr/bin/env python
"""E141 -- nothing set by hand: gridbp.fit_auto on every problem of E139, given the noisy training sequences and their noise.

E139 selects with 256 validation sequences seen at twelve noise levels. Here the method gets the training set only: grid,
kernel family, size and number of EM steps come from it (cross-validated evidence), and the test set is read once.
One JSON per problem; workers share the folder through lock files, as in E139.

    python experiments/e141_auto_end_to_end.py --out outputs/E141 --device cuda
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

PROBLEMS = e139.CELLS + e139.CALCIUM


def run(cell, a, device, budget):
    prob = ad.problem(*cell, **(dict(n_val=8, n_test=32) if a.quick else {}))
    t0 = time.perf_counter()
    kw = dict(ladder=(10, 40), candidates=("mixture1", "energy8")) if a.quick else {}
    m = auto.fit_auto(prob.X, prob.alpha, prob.var, stationary=prob.stationary, device=str(device), budget=budget, seed=prob.seed, **kw)
    seconds = time.perf_counter() - t0
    out = dict(dataset=cell[0], seed=cell[1], n=cell[2], n_train=len(prob.X), family=m.report["chosen"]["family"], half_width=m.grid.half_width,
               points=m.grid.n, em_steps=m.report["chosen"]["em_steps"], seconds=seconds, report=m.report)
    A, N = ad.reference_grid(cell[0])
    best = e139.exact_predictions(cell[0], prob, device, budget)
    own = m.grid_for(prob.test.Y, prob.test.alpha, prob.test.var)          # what m.denoise would use on these sequences
    out.update(test_half_width=own.half_width, test_points=own.n)
    for tag, G in (("own", own), ("ref", grids.uniform(A, N))):             # its own grid is the result; the paper's grid checks it
        lk, g, w = m.log_kernel(G)
        r = em.score(lk, g, w, em.Laws([prob.stationary], g, w)(lk), [prob.test], budget, best=[best[0] if best else None])
        out.update({f"test_dsm_{tag}": float(r["dsm"][0]), f"test_ev_{tag}": float(r["ev"][0]), f"excess_{tag}": float(r["excess"][0])})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan", default="all", help="unused: hpc/gridbp.sbatch passes it")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--datasets", default="")
    ap.add_argument("--budget-gb", type=float, default=0.0)
    ap.add_argument("--max-hours", type=float, default=1e9)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    dev = torch.device(a.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda, but no CUDA device is visible: refusing to run on the CPU")
    budget = a.budget_gb * 2 ** 30 or (0.5 * torch.cuda.mem_get_info(dev)[0] if dev.type == "cuda" else 2.0 ** 30)
    out = Path(a.out) / "problems"
    out.mkdir(parents=True, exist_ok=True)
    (out.parent / f"params_{e139.WORKER}.json").write_text(json.dumps(dict(vars(a), torch=torch.__version__, candidates=auto.CANDIDATES, ladder=auto.LADDER,
                                                                         device_name=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"), indent=1))
    t0, failed = time.time(), 0
    todo = [c for c in PROBLEMS if (not a.datasets or c[0] in a.datasets.split(",")) and not (a.quick and (c[1] or c[2] > 32))]
    for c in todo:
        f = out / f"{c[0]}_s{c[1]}_n{c[2]}.json"
        if f.exists() or time.time() - t0 > 3600 * a.max_hours or not e139.claim(f.with_suffix(".lock")):
            continue
        try:
            r = run(c, a, dev, budget)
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
        print(f"{f.stem}: {r['seconds']:.0f} s, {r['family']}, [-{r['half_width']}, {r['half_width']}] x {r['points']}, {r['em_steps']} steps, "
              f"test {r['test_dsm_own']:.5f} (paper's grid {r['test_dsm_ref']:.5f})", flush=True)
    if failed:
        raise SystemExit(f"{failed} failed")


if __name__ == "__main__":
    main()
