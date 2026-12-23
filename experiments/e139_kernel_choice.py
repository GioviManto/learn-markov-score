#!/usr/bin/env python
"""E139 -- which kernel family, how large, and on which grid: every choice fitted on every dataset, on GPUs.

One "stack" is a group of fits that share a family, a capacity and a training grid policy; its fits differ in dataset, seed and
training size and run as one batch on one device (packages/gridbp). A stack writes one JSON (rows) and one npz (the
selected parameters). Workers share a run through its folder: each takes the next stack nobody has claimed (an exclusive lock
file), so any number of GPUs or nodes can join or leave, and a restarted run resumes where it stopped.

    python experiments/e139_kernel_choice.py --out outputs/E139 --plan main --device cuda
    python experiments/e139_kernel_choice.py --out outputs/E139_quick --plan main --quick

Every fit is validated at a ladder of EM iterations by two numbers, the denoising loss (DSM) and the held-out evidence; the
test loss is computed at the iteration each of them picks. Scoring always uses the paper's grid, whatever grid trained it.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adaptive_data as ad  # noqa: E402
from gridbp import em, grids  # noqa: E402
from gridbp.families import make  # noqa: E402

FAMILIES = ("mixture1", "mixture2", "mixture4", "mixture8", "mixture16", "energy4", "energy8", "energy16", "energy32", "energy64",
            "mdn2", "mdn4", "mdn8", "fourier4", "fourier12", "spline11", "spline23", "tilt4x16")
LADDER = (10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800, 1200, 1600, 2400)          # E56's
SYN_SIZES, SEEDS = (32, 128, 512, 2048), tuple(range(8))
GRID_POLICIES = ("ref", "u201", "u101", "u65", "auto", "c2f")


CELLS = [(d, s, n) for n in SYN_SIZES for d in ad.SYNTHETIC for s in SEEDS] + [("hairpin", s, n) for n in (16, 64, 256) for s in SEEDS]
CALCIUM = [(f"calcium{k}", s, n) for n in (16, 128, 512) for k in (3, 7, 8) for s in range(4)]
# E143: the same cells on seeds E139 to E142 did not use, for the nine families fit_auto chooses from there
FRESH_SEEDS = {False: tuple(range(8, 16)), True: tuple(range(4, 8))}                       # synthetic chains and hairpin; calcium
FRESH_FAMILIES = ("mixture1", "mixture2", "mixture4", "mixture8", "energy8", "energy16", "energy32", "mdn4", "tilt4x16")
FRESH = [(d, s, n) for d, n in sorted({(c[0], c[2]) for c in CELLS + CALCIUM}) for s in FRESH_SEEDS[d.startswith("calcium")]]


def plan(name: str):
    """[(family, training grid policy, [(dataset, seed, n), ...])]: one entry per family, policy and scoring grid."""
    if name == "repro":
        return [("energy16", "ref", [c for c in CELLS if c[0] == "hairpin"]), ("energy16", "ref", [c for c in CALCIUM if c[1] == 0 and c[2] < 512])]
    if name == "fresh":
        return [(f, "ref", [c for c in FRESH if c[0].startswith("calcium") == k]) for f in FRESH_FAMILIES for k in (False, True)]
    if name == "all":
        return plan("main") + plan("grid")
    pairs = [(f, "ref") for f in FAMILIES] if name == "main" else [(f, g) for f in ("energy16", "mixture8") for g in GRID_POLICIES[1:]]
    return [(f, g, c) for f, g in pairs for c in (CELLS, CALCIUM)]


def split_stack(entry, cap: int):
    """Stacks of at most `cap` fits. Similar training sizes go together, so little of a stack is padding."""
    f, g, c = entry
    if g == "auto" and len({x[0] == "hairpin" for x in c}) == 2:      # the stack shares one N: do not let the hairpin set it for all
        return split_stack((f, g, [x for x in c if x[0] == "hairpin"]), cap) + split_stack((f, g, [x for x in c if x[0] != "hairpin"]), cap)
    c = sorted(c, key=lambda x: x[2])
    small, large = [x for x in c if x[2] <= 512], [x for x in c if x[2] > 512]
    return [(f, g, part[i:i + cap]) for part in (small, large) for i in range(0, len(part), cap)]


# milliseconds per EM iteration and fit on the 401-point grid, from the H100 profile of 23 Dec (rounded up); only sizes the stacks
COST = {"mixture1": 2, "mixture2": 3, "mixture4": 4.5, "mixture8": 7, "mixture16": 13, "energy4": 4, "energy8": 4.5, "energy16": 5.5, "energy32": 9,
        "energy64": 17, "mdn2": 2.5, "mdn4": 3, "mdn8": 4, "fourier4": 4, "fourier12": 9, "spline11": 7, "spline23": 7, "tilt4x16": 9}


def fits_per_stack(family: str, n_grid: int, ms_per_iter: float = 240.0) -> int:
    """At most 48 fits, and few enough that a stack of 2,400 iterations ends in about ten minutes (jobs are short)."""
    return max(1, min(48, int(ms_per_iter / (COST[family] * (n_grid / 401) ** 2))))


def stack_grids(policy, problems, A, N, device):
    """(regrid, schedule, info): the training grid of a policy. The reference grid is (A, N)."""
    def tensors(hw, n):
        gs = [grids.uniform(h, n) for h in hw]
        return tuple(torch.as_tensor(np.stack([getattr(x, k) for x in gs]), device=device) for k in ("points", "weights"))
    F = len(problems)
    if policy == "ref":
        return None, None, dict(train_A=[A] * F, train_N=N)
    if policy == "c2f":                                  # coarse, then finer, then the reference grid for the last stretch
        size = {"c": (N - 1) // 4 + 1, "m": (N - 1) // 2 + 1, "f": N}
        return (lambda tag: tensors([A] * F, size[tag])), [(0, "c"), (300, "m"), (800, "f")], dict(train_A=[A] * F, train_N=size["c"])
    if policy == "auto":
        hw = [min(A, grids.data_half_width(p.X, p.alpha, p.var)) for p in problems]
        n = max(grids.start_points(h, p.X, p.alpha, p.var) for h, p in zip(hw, problems))
    else:                                                # u<points on the reference half-width of 8>; same spacing elsewhere
        hw, n = [A] * F, int(round((int(policy[1:]) - 1) * A / 8.0)) + 1
    n |= 1
    return (lambda tag: tensors(hw, n)), [(0, "t")], dict(train_A=hw, train_N=n)


def run_stack(entry, a, device, budget):
    family, policy, cells = entry
    A, N = ad.reference_grid(cells[0][0])
    if a.quick:
        N = 101
    sizes = dict(n_val=32, n_test=32) if a.quick else {}
    probs = [ad.problem(*c, **sizes) for c in cells]
    G = grids.uniform(A, N)
    F = len(probs)
    g, w = (torch.as_tensor(np.tile(x, (F, 1)), device=device) for x in (G.points, G.weights))
    ladder = (2, 4) if a.quick else tuple(x for x in LADDER if x <= a.top)
    regrid, sched, info = stack_grids(policy, probs, A, N, device)
    fam = make(family, A)
    params, extra = None, {}
    if family.startswith("tilt"):                         # starts from the fitted mixture its name contains
        base = make(f"mixture{fam.components}")
        f0 = em.fit(base, probs, g, w, ladder[: max(1, len(ladder) - 3)], budget=budget, regrid=regrid, schedule=sched)
        params = fam.init([p.seed for p in probs], device, mixture=f0.params_at(f0.pick(), device))
        extra = dict(start_seconds=f0.seconds)
    ft = em.fit(fam, probs, g, w, ladder, budget=budget, params=params, regrid=regrid, schedule=sched)
    rows, theta = [], {}
    exact = [exact_predictions(c[0], p, device, budget) for c, p in zip(cells, probs)]
    for by in ("dsm", "ev"):
        rung = ft.pick(by)
        p = ft.params_at(rung, device)
        lk = fam.log_k(p, g, g, w)
        te = em.score(lk, g, w, em.Laws([q.stationary for q in probs], g, w)(lk), [q.test for q in probs], budget,
                      best=[None if x is None else x[0] for x in exact])
        theta.update({f"{by}/{k}": x.cpu().numpy() for k, x in p.items()})
        for f, (d, s, n) in enumerate(cells):
            rows.append(dict(dataset=d, seed=s, n=n, n_train=len(probs[f].X), family=family, grid=policy, by=by, n_params=fam.n_params,
                             checkpoint=int(ft.ladder[rung[f]]), at_cap=int(rung[f] == len(ft.ladder) - 1), test_dsm=float(te["dsm"][f]),
                             test_ev=float(te["ev"][f]), excess=float(te["excess"][f]),
                             bayes_dsm=exact[f][1] if exact[f] else None, bayes_ev=exact[f][2] if exact[f] else None, val_dsm=float(ft.val_dsm[rung[f], f]), val_ev=float(ft.val_ev[rung[f], f]),
                             train_ev=float(ft.train_ev[rung[f], f]), test_levels=[float(x) for x in te["per_level"][f]],
                             train_A=float(info["train_A"][f]), train_N=int(info["train_N"]), stack=F, stack_seconds=ft.seconds, **extra))
    curves = dict(ladder=ft.ladder, val_dsm=ft.val_dsm.T.tolist(), val_ev=ft.val_ev.T.tolist(), train_ev=ft.train_ev.T.tolist())
    return rows, curves, theta


_BEST: dict = {}


def exact_predictions(dataset, prob, device, budget):
    """The true kernel's noise predictions on a problem's test sequences, and its own losses; None on real data."""
    key = (prob.key[0], prob.key[1])
    if dataset not in ad.SYNTHETIC:
        return None
    if key not in _BEST:
        A, N = ad.reference_grid(dataset)
        G, k = grids.uniform(A, N), ad.true_kernel(dataset)
        t = lambda x: torch.as_tensor(np.asarray(x)[None], device=device)                     # noqa: E731
        mu = t(k.log_stationary(G.points)) if dataset in ad.FIELD else None
        r = em.score(t(k.log_transition_matrix(G.points)), t(G.points), t(G.weights), mu, [prob.test], budget, keep=True)
        _BEST[key] = (r["pred"][0], float(r["dsm"][0]), float(r["ev"][0]))
    return _BEST[key]


WORKER = f"{os.environ.get('SLURM_JOB_ID', 'local')}_{socket.gethostname().split('.')[0]}_{os.getpid()}"


def claim(lock: Path, stale_hours: float = 1.5) -> bool:
    """Take a stack for this worker. A lock older than any stack can last belongs to a worker that died."""
    if lock.exists() and time.time() - lock.stat().st_mtime > 3600 * stale_hours:
        lock.unlink(missing_ok=True)
    try:
        with open(lock, "x") as fh:
            fh.write(WORKER)
        return True
    except FileExistsError:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan", default="main", choices=("repro", "main", "grid", "all", "fresh"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--families", default="")
    ap.add_argument("--policies", default="")
    ap.add_argument("--top", type=int, default=2400)
    ap.add_argument("--budget-gb", type=float, default=0.0, help="0: 60%% of the free device memory")
    ap.add_argument("--max-hours", type=float, default=1e9, help="start no new stack after this long")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    dev = torch.device(a.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda, but no CUDA device is visible: refusing to run on the CPU")
    free = torch.cuda.mem_get_info(dev)[0] if dev.type == "cuda" else 2 * 2 ** 30
    budget = a.budget_gb * 2 ** 30 or 0.6 * free
    if dev.type == "cuda":                               # the card may be shared: never hold much more than the budget
        torch.cuda.set_per_process_memory_fraction(min(1.0, 1.5 * budget / torch.cuda.mem_get_info(dev)[1]), torch.cuda.current_device())
    out = Path(a.out)
    (out / "stacks").mkdir(parents=True, exist_ok=True)
    entries = plan(a.plan)
    if a.quick:
        entries = [(f, g, [x for x in c if x[1] == 0 and x[2] <= 32]) for f, g, c in entries]
    if a.families:
        entries = [e for e in entries if e[0] in a.families.split(",")]
    if a.policies:
        entries = [e for e in entries if e[1] in a.policies.split(",")]
    jobs = []
    for e in entries:
        jobs += split_stack(e, fits_per_stack(e[0], ad.reference_grid(e[2][0][0])[1]))
    t0, done = time.time(), 0
    info = dict(vars(a), torch=torch.__version__, device_name=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu", n_stacks=len(jobs))
    (out / f"params_{a.plan}_{WORKER}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)
    for e in jobs:
        c = e[2]
        name = f"{e[0]}_{e[1]}_{'calcium' if c[0][0].startswith('calcium') else 'main'}_n{c[0][2]}-{c[-1][2]}_{c[0][0]}s{c[0][1]}_F{len(c)}"
        f = out / "stacks" / f"{name}.json"
        if f.exists():
            continue
        if time.time() - t0 > 3600 * a.max_hours:
            print("time budget reached", flush=True)
            break
        if not claim(out / "stacks" / f"{name}.lock"):
            continue
        t1 = time.time()
        try:
            rows, curves, theta = run_stack(e, a, dev, budget)
        except Exception as exc:                          # one stack failing must not end the shard; it is counted below
            (out / "stacks" / f"{name}.failed").write_text(repr(exc))
            (out / "stacks" / f"{name}.lock").unlink(missing_ok=True)
            print(f"FAILED {name}: {exc!r}", flush=True)
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            continue
        np.savez_compressed(out / "stacks" / f"{name}.npz", **theta)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(rows=rows, curves=curves, cells=e[2])))
        tmp.replace(f)
        (out / "stacks" / f"{name}.failed").unlink(missing_ok=True)
        done += 1
        best = [r["test_dsm"] for r in rows if r["by"] == "dsm"]
        print(f"{name}: {time.time() - t1:.1f} s, {1e3 * rows[0]['stack_seconds'] / max(curves['ladder']) / len(e[2]):.2f} ms/iter/fit, "
              f"median test {np.median(best):.5f}", flush=True)
    bad = sorted((out / "stacks").glob("*.failed"))
    if bad:
        print(f"{len(bad)} failed stacks", flush=True)
        raise SystemExit(0 if done else 1)                # a chain of jobs goes on as long as each one gets something done


if __name__ == "__main__":
    main()
