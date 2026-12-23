#!/usr/bin/env python
"""E139, D4: instead of picking one kernel, combine all of them with weights fitted to the validation evidence.

Reads the parameters E139 saved (grid policy "ref"), fits nothing but the weights. For each (dataset, seed, n), one row per rule:
    pick-dsm, pick-ev    the family with the lowest validation DSM / the highest validation evidence
    stack                gridbp.select: weights maximising the validation evidence, one set of weights per problem
    average              equal weights, still reweighted per sequence by each kernel's evidence for it

    python experiments/e139_stacking.py --run outputs/hpc_E139 --device cuda
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adaptive_data as ad  # noqa: E402
import e139_kernel_choice as e139  # noqa: E402
from gridbp import em, grids, select  # noqa: E402
from gridbp.families import make  # noqa: E402


def index(run: Path):
    """{(dataset, seed, n): {family: (npz path, position in the stack)}} for the fits on the paper's grid."""
    out = {}
    for f in sorted((run / "stacks").glob("*.json")):
        d = json.loads(f.read_text())
        r = d["rows"][0]
        if r["grid"] == "ref":
            for i, c in enumerate(d["cells"]):
                out.setdefault(tuple(c), {})[r["family"]] = (f.with_suffix(".npz"), i)
    return out


def level_mean(x, level):
    return float(np.mean([x[level == j].mean() for j in range(int(level.max()) + 1)]))


def combine_cell(cell, fams, device, budget, sizes):
    A, N = ad.reference_grid(cell[0])
    G = grids.uniform(A, N)
    names = [f for f in e139.FAMILIES if f in fams]
    prob = ad.problem(*cell, **sizes)
    g, w = (torch.as_tensor(x[None], device=device) for x in (G.points, G.weights))
    lks = []
    for name in names:
        path, i = fams[name]
        with np.load(path) as z:
            p = {k[4:]: torch.as_tensor(z[k][i:i + 1], device=device) for k in z.files if k.startswith("dsm/")}
        lks.append(make(name, A).log_k(p, g, g, w))
    lk = torch.cat(lks)
    M = len(names)
    gM, wM = g.expand(M, -1), w.expand(M, -1)
    mu = em.Laws([prob.stationary] * M, gM, wM)(lk)
    va, te = (em.score(lk, gM, wM, mu, [s] * M, budget, keep=True) for s in (prob.val, prob.test))
    best = e139.exact_predictions(cell[0], prob, device, budget)
    ps_v, ps_t = (np.where(np.isfinite(r["per_seq"]), r["per_seq"], -1e300) for r in (va, te))
    pred_t = np.nan_to_num(te["pred"])                      # a kernel that lost all mass has weight zero through its evidence
    stack = select.stacking_weights(ps_v)
    rules = {"pick-dsm": np.eye(M)[select.pick(val_dsm=va["dsm"])], "pick-ev": np.eye(M)[select.pick(val_ev=va["ev"])],
             "stack": stack, "average": np.full(M, 1.0 / M)}
    rows = []
    for rule, wt in rules.items():
        pred = select.combine(ps_t, pred_t, wt)
        rows.append(dict(dataset=cell[0], seed=cell[1], n=cell[2], rule=rule, n_kernels=int((wt > 1e-3).sum()), top=names[int(np.argmax(wt))],
                         test_dsm=level_mean(((prob.test.eps - pred) ** 2).mean(1), prob.test.level),
                         excess=level_mean(((best[0] - pred) ** 2).mean(1), prob.test.level) if best else "",
                         weights=json.dumps({f: round(float(x), 4) for f, x in zip(names, wt) if x > 1e-3})))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--datasets", default="", help="only these, comma separated")
    ap.add_argument("--quick", action="store_true", help="32 validation and test sequences; do not require all families")
    a = ap.parse_args()
    run, dev = Path(a.run), torch.device(a.device)
    budget = 0.5 * torch.cuda.mem_get_info(dev)[0] if dev.type == "cuda" else 1.0 * 2 ** 30
    cells = {c: f for c, f in index(run).items() if not a.datasets or c[0] in a.datasets.split(",")}
    short = {c: sorted(set(e139.FAMILIES) - set(f)) for c, f in cells.items() if len(f) < len(e139.FAMILIES)}
    if short and not a.quick:
        raise SystemExit(f"{len(short)} of {len(cells)} problems miss families, e.g. {next(iter(short.items()))}")
    rows, t0 = [], time.time()
    for c in sorted(cells):
        rows += combine_cell(c, cells[c], dev, budget, dict(n_val=32, n_test=32) if a.quick else {})
        print(f"{time.time() - t0:7.1f} s  {c}  " + "  ".join(f"{r['rule']} {r['test_dsm']:.5f}" for r in rows[-4:]), flush=True)
    with open(run / f"stacking{'_' + a.datasets.replace(',', '-') if a.datasets else ''}.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
