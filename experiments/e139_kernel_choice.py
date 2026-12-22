#!/usr/bin/env python
"""E139 -- which kernel family, how large, and on which grid: every choice fitted on every dataset, on GPUs.

One "stack" is a group of fits that share a family, a capacity, a training size and a training grid policy; its fits differ
in dataset and seed and run as one batch on one device (packages/gridbp). A stack writes one JSON (rows) and one npz (the
selected parameters), so a run resumes where it stopped and several devices share a run by --shard i/k.

    python experiments/e139_kernel_choice.py --out outputs/E139 --plan main --device cuda --shard 0/2
    python experiments/e139_kernel_choice.py --out outputs/E139_quick --plan main --quick

Every fit is validated at a ladder of EM iterations by two numbers, the denoising loss (DSM) and the held-out evidence; the
test loss is computed at the iteration each of them picks. Scoring always uses the paper's grid, whatever grid trained it.
"""
from __future__ import annotations

import argparse
import json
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


def plan(name: str):
    """[(family, training grid policy, n, [(dataset, seed), ...])]"""
    syn = [(d, s) for d in ad.SYNTHETIC for s in SEEDS]
    hair, cal = [("hairpin", s) for s in SEEDS], [(f"calcium{k}", s) for k in (3, 7, 8) for s in range(4)]
    cells = [(n, syn) for n in SYN_SIZES] + [(n, hair) for n in (16, 64, 256)] + [(n, cal) for n in (16, 128, 512)]
    if name == "repro":
        return [("energy16", "ref", n, hair) for n in (16, 64, 256)] + [("energy16", "ref", n, [(f"calcium{k}", 0) for k in (3, 7, 8)]) for n in (16, 128)]
    if name == "main":
        return [(f, "ref", n, c) for f in FAMILIES for n, c in cells]
    if name == "grid":
        return [(f, g, n, c) for f in ("energy16", "mixture8") for g in GRID_POLICIES[1:] for n, c in cells]
    raise ValueError(name)


def split_stack(entry, cap: int):
    f, g, n, c = entry
    return [(f, g, n, c[i:i + cap]) for i in range(0, len(c), cap)]


def fits_per_stack(family: str, n_grid: int, budget: float) -> int:
    """How many fits the M-step's autograd graph allows: about eight (K, J, width) arrays per fit, J half the grid."""
    fam = make(family)
    width = {"energy": 2 * getattr(fam, "hidden", 1), "tilt": 2 * getattr(fam, "hidden", 1) + 8, "mdn": 2 * getattr(fam, "components", 1),
             "mixture": 3 * getattr(fam, "components", 1), "fourier": 4 * getattr(fam, "m", 1), "spline": 24}[family.rstrip("0123456789x")]
    return max(1, min(48, int(budget / (8 * 4 * max(width, 8) * n_grid ** 2 * 0.6))))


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
        n = max(grids.start_points(h, p.alpha, p.var, steps_per_sd=2.0) for h, p in zip(hw, problems))
    else:                                                # u<points on the reference half-width of 8>; same spacing elsewhere
        hw, n = [A] * F, int(round((int(policy[1:]) - 1) * A / 8.0)) + 1
    n |= 1
    return (lambda tag: tensors(hw, n)), [(0, "t")], dict(train_A=hw, train_N=n)


def run_stack(entry, a, device, budget):
    family, policy, n, cells = entry
    A, N = ad.reference_grid(cells[0][0])
    if a.quick:
        N = 101
    sizes = dict(n_val=32, n_test=32) if a.quick else {}
    probs = [ad.problem(d, s, n, **sizes) for d, s in cells]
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
    for by in ("dsm", "ev"):
        rung = ft.pick(by)
        p = ft.params_at(rung, device)
        lk = fam.log_k(p, g, g, w)
        te = em.score(lk, g, w, em.Laws([q.stationary for q in probs], g, w)(lk), [q.test for q in probs], budget)
        theta.update({f"{by}/{k}": x.cpu().numpy() for k, x in p.items()})
        for f, (d, s) in enumerate(cells):
            rows.append(dict(dataset=d, seed=s, n=n, n_train=len(probs[f].X), family=family, grid=policy, by=by, n_params=fam.n_params,
                             checkpoint=int(ft.ladder[rung[f]]), at_cap=int(rung[f] == len(ft.ladder) - 1), test_dsm=float(te["dsm"][f]),
                             test_ev=float(te["ev"][f]), val_dsm=float(ft.val_dsm[rung[f], f]), val_ev=float(ft.val_ev[rung[f], f]),
                             train_ev=float(ft.train_ev[rung[f], f]), test_levels=[float(x) for x in te["per_level"][f]],
                             train_A=float(info["train_A"][f]), train_N=int(info["train_N"]), stack=F, stack_seconds=ft.seconds, **extra))
    curves = dict(ladder=ft.ladder, val_dsm=ft.val_dsm.T.tolist(), val_ev=ft.val_ev.T.tolist(), train_ev=ft.train_ev.T.tolist())
    return rows, curves, theta


def bayes_rows(device, budget, quick):
    """The true kernel scored on the same test sequences: the loss nothing can beat."""
    rows = []
    for d in ad.SYNTHETIC:
        A, N = ad.reference_grid(d)
        k = ad.true_kernel(d)
        G = grids.uniform(A, 101 if quick else N)
        probs = [ad.problem(d, s, 32, **(dict(n_val=32, n_test=32) if quick else {})) for s in SEEDS[: 1 if quick else 8]]
        F = len(probs)
        g, w = (torch.as_tensor(np.tile(x, (F, 1)), device=device) for x in (G.points, G.weights))
        lk = torch.as_tensor(np.tile(k.log_transition_matrix(G.points), (F, 1, 1)), device=device)
        mu = torch.as_tensor(np.tile(k.log_stationary(G.points), (F, 1)), device=device) if d in ad.FIELD else None
        for part in ("val", "test"):
            r = em.score(lk, g, w, mu, [getattr(p, part) for p in probs], budget)
            rows += [dict(dataset=d, seed=s, part=part, dsm=float(r["dsm"][s]), ev=float(r["ev"][s]),
                          levels=[float(x) for x in r["per_level"][s]]) for s in range(F)]
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan", default="main", choices=("repro", "main", "grid"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--families", default="")
    ap.add_argument("--sizes", default="")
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
    out = Path(a.out)
    (out / "stacks").mkdir(parents=True, exist_ok=True)
    entries = plan(a.plan)
    if a.quick:
        entries = [(f, g, 16 if c[0][0] in ("hairpin",) or c[0][0].startswith("calcium") else 32, c[:: max(1, len(c) // 3)]) for f, g, n, c in entries if n in (16, 32)]
    if a.families:
        entries = [e for e in entries if e[0] in a.families.split(",")]
    if a.sizes:
        entries = [e for e in entries if str(e[2]) in a.sizes.split(",")]
    jobs = []
    for e in entries:
        jobs += split_stack(e, fits_per_stack(e[0], ad.reference_grid(e[3][0][0])[1], budget if dev.type == "cuda" else 2 ** 31))
    i, k = map(int, a.shard.split("/"))
    t0 = time.time()
    if i == 0 and not (out / "bayes.json").exists() and a.plan != "repro":
        (out / "bayes.json").write_text(json.dumps(bayes_rows(dev, budget, a.quick)))
    info = dict(vars(a), torch=torch.__version__, device_name=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu", n_stacks=len(jobs))
    (out / f"params_{a.plan}_{i}of{k}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)
    for e in jobs[i::k]:
        kind = "calcium" if e[3][0][0].startswith("calcium") else ("hairpin" if e[3][0][0] == "hairpin" else "syn")
        name = f"{e[0]}_{e[1]}_{kind}_n{e[2]}_{e[3][0][0]}s{e[3][0][1]}_F{len(e[3])}"
        f = out / "stacks" / f"{name}.json"
        if f.exists():
            continue
        if time.time() - t0 > 3600 * a.max_hours:
            print("time budget reached", flush=True)
            break
        t1 = time.time()
        try:
            rows, curves, theta = run_stack(e, a, dev, budget)
        except Exception as exc:                          # one stack failing must not end the shard; it is counted below
            (out / "stacks" / f"{name}.failed").write_text(repr(exc))
            print(f"FAILED {name}: {exc!r}", flush=True)
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            continue
        np.savez_compressed(out / "stacks" / f"{name}.npz", **theta)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(rows=rows, curves=curves, cells=e[3])))
        tmp.replace(f)
        best = [r["test_dsm"] for r in rows if r["by"] == "dsm"]
        print(f"{name}: {time.time() - t1:.1f} s, {1e3 * rows[0]['stack_seconds'] / max(curves['ladder']) / len(e[3]):.2f} ms/iter/fit, "
              f"median test {np.median(best):.5f}", flush=True)
    bad = sorted((out / "stacks").glob("*.failed"))
    if bad:
        print(f"{len(bad)} failed stacks", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
