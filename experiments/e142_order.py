#!/usr/bin/env python
"""E142 -- does held-out evidence find how far back a chain remembers?

fit_auto(max_order=2) on chains whose order is known, first (Gaussian, Laplace, Allen-Cahn at T 0.3) and second (Gaussian and Laplace
AR(2)), and on the DNA hairpin. Training sequences only, as in E141. One JSON per problem; workers share the folder.

    python experiments/e142_order.py --out outputs/E142 --device cuda
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adaptive_data as ad  # noqa: E402
import e139_kernel_choice as e139  # noqa: E402
from gridbp import auto, em, grids, order2  # noqa: E402
from gridbp.checkpoint import Checkpoint, OutOfTime  # noqa: E402

A1, A2 = 0.5, 0.4                                       # a_i = A1 a_{i-1} + A2 a_{i-2} + noise, unit variance, lag-one correlation 0.83
R1 = A1 / (1 - A2)
V1, V2 = 1 - R1 ** 2, (1 - A2 ** 2) * (1 - R1 ** 2)     # innovation variances of the second site and of every later one
FIRST, SECOND = ("gauss", "laplace", "field_T0.3"), ("gauss2", "laplace2")
PROBLEMS = [(d, s, n) for n in (32, 128, 512) for d in FIRST + SECOND for s in range(8)] + [("hairpin", s, n) for n in (16, 64, 256) for s in range(8)]


def draw(rng, kind, n, L=ad.D):
    z = rng.standard_normal((n, L)) if kind == "gauss2" else rng.laplace(scale=np.sqrt(0.5), size=(n, L))
    a = np.empty((n, L))
    a[:, 0] = rng.standard_normal(n)
    a[:, 1] = R1 * a[:, 0] + np.sqrt(V1) * z[:, 1]
    for i in range(2, L):
        a[:, i] = A1 * a[:, i - 1] + A2 * a[:, i - 2] + np.sqrt(V2) * z[:, i]
    return a


@functools.lru_cache(maxsize=16)
def scored(kind, seed, n_val, n_test):
    out = []
    for part, n in (("val", n_val), ("test", n_test)):
        rng = ad.rng_for(f"e142-{part}", kind, seed)
        out.append(ad._bundle_draws(rng, draw(rng, kind, n)))
    return tuple(out)


def problem(d, seed, n, **sizes):
    if d not in SECOND:
        return ad.problem(d, seed, n, **sizes)
    val, test = scored(d, seed, sizes.get("n_val", 256), sizes.get("n_test", 512))
    X, al, va = ad._one_view(draw(ad.rng_for("e142-train", d, seed, n), d, n), ad.rng_for("e142-split", d, seed, n), ad.rng_for("e142-noise", d, seed, n))
    return em.Problem((d, seed, n), X, al, va, val, test, ad._start("e142-init", d, seed, n))


def true_tables(kind, G, device):
    g = torch.as_tensor(G.points, device=device)
    dens = (lambda r, v: -0.5 * r ** 2 / v - 0.5 * np.log(2 * np.pi * v)) if kind == "gauss2" else (lambda r, v: -torch.abs(r) / np.sqrt(v / 2) - 0.5 * np.log(2 * v))
    lk1 = dens(g[:, None] - R1 * g[None], V1)
    lk2 = dens(g[:, None, None] - A1 * g[None, :, None] - A2 * g[None, None, :], V2)
    return lk1[None], lk2.reshape(1, G.n, -1), g[None], torch.as_tensor(G.weights, device=device)[None]


_TRUE: dict = {}


def truth(cell, prob, device, budget, points=201):
    """The exact denoiser's noise predictions on the test sequences and its loss; None on real data."""
    if cell[0] in FIRST:
        return e139.exact_predictions(cell[0], prob, device, budget)
    if cell[0] == "hairpin":
        return None
    if cell[:2] not in _TRUE:
        lk1, lk2, g, w = true_tables(cell[0], grids.uniform(8.0, points), device)
        r = order2.score(lk1, lk2, g, w, -0.5 * g ** 2 - 0.5 * np.log(2 * np.pi), [prob.test], budget, keep=True)
        _TRUE[cell[:2]] = (r["pred"][0], float(r["dsm"][0]), float(r["ev"][0]))
    return _TRUE[cell[:2]]


def level_mean(x, level):
    return float(np.mean([x[level == j].mean() for j in range(int(level.max()) + 1)]))


def run(cell, a, device, budget, keep):
    prob = problem(*cell, **(dict(n_val=8, n_test=16) if a.quick else {}))
    kw = dict(ladder=(5, 20), candidates=("mixture1",), folds=2, grid=grids.uniform(6.0, 41)) if a.quick else {}
    m = auto.fit_auto(prob.X, prob.alpha, prob.var, stationary=prob.stationary, max_order=2, device=str(device), budget=budget, seed=prob.seed,
                      checkpoint=keep, **kw)
    out = dict(dataset=cell[0], seed=cell[1], n=cell[2], order=m.order, points=m.grid.n, half_width=m.grid.half_width, family=m.report["chosen"]["family"],
               seconds=keep.spent())
    pair = m.report["order"].pop("fitted")
    out["report"] = m.report
    out.update({k: m.report["order"][k] for k in ("gain_per_site", "se", "em_steps", "control_steps")})
    best, G, T = truth(cell, prob, device, budget, 81 if a.quick else 201), m.grid_for(prob.test.Y, prob.test.alpha, prob.test.var), prob.test
    lk, g, w = m.log_kernel(G)
    one = em.score(lk, g, w, em.Laws([prob.stationary], g, w)(lk), [T], budget, keep=True)
    lk1, lk2, g, w, mu = m.pair_tables(G, pair)
    two = order2.score(lk1, lk2, g, w, mu, [T], budget, keep=True)
    for tag, r in (("first", one), ("second", two)):
        out[f"dsm_{tag}"], out[f"ev_{tag}"] = float(r["dsm"][0]), float(r["ev"][0])
        out[f"excess_{tag}"] = level_mean(((r["pred"][0] - best[0]) ** 2).mean(1), T.level) if best else None
    out["dsm_true"] = best[1] if best else None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan", default="all", help="unused: hpc/gridbp.sbatch passes it")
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
    budget = a.budget_gb * 2 ** 30 or (0.5 * torch.cuda.mem_get_info(dev)[0] if dev.type == "cuda" else 1.0 * 2 ** 30)
    out = Path(a.out) / "problems"
    out.mkdir(parents=True, exist_ok=True)
    (out.parent / f"params_{e139.WORKER}.json").write_text(json.dumps(dict(vars(a), torch=torch.__version__, a1=A1, a2=A2, order_ladder=order2.LADDER,
                                                                         device_name=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"), indent=1))
    t0, failed = time.time(), 0
    for c in PROBLEMS:
        if (a.datasets and c[0] not in a.datasets.split(",")) or (a.quick and (c[1] or c[2] > 32)):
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
        print(f"{f.stem}: {r['seconds']:.0f} s, {r['points']} points, order {r['order']} (gain {r['gain_per_site']:+.4f} +- {r['se']:.4f}), "
              f"DSM first {r['dsm_first']:.5f} second {r['dsm_second']:.5f} true {r['dsm_true'] or float('nan'):.5f}", flush=True)
    if failed:
        raise SystemExit(f"{failed} failed")


if __name__ == "__main__":
    main()
