"""E139, integrity check: do the finished stacks still give their recorded scores on the current engine?

On 23 December the engine was fixed (long calcium spikes underflowed; commit 27c6cf1) while E139 was running. Calcium stacks of the families with
Gaussian tails made by the old engine are redone. Every other stack is checked here: its saved kernels are scored again and compared with the
recorded validation and test values. One row per stack: the largest absolute difference, and how many recorded curve values are not finite.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import adaptive_data as ad
import numpy as np
import torch
from gridbp import em, grids
from gridbp.families import make


def rescore(path: Path, device, budget) -> dict:
    d = json.loads(path.read_text())
    cells, rows = [tuple(c) for c in d["cells"]], d["rows"]
    theta = np.load(path.with_suffix(".npz"))
    probs = [ad.problem(*c) for c in cells]
    A, N = ad.reference_grid(cells[0][0])
    G = grids.uniform(A, N)
    g, w = (torch.as_tensor(np.tile(x, (len(cells), 1)), device=device) for x in (G.points, G.weights))
    fam, worst = make(rows[0]["family"], A), {}
    for by in ("dsm", "ev"):
        p = {k.split("/", 1)[1]: torch.as_tensor(theta[k], device=device) for k in theta.files if k.startswith(by + "/")}
        lk = fam.log_k(p, g, g, w)
        mu = em.Laws([q.stationary for q in probs], g, w)(lk)
        mine = {(r["dataset"], r["seed"], r["n"]): r for r in rows if r["by"] == by}
        for split in ("val", "test"):
            s = em.score(lk, g, w, mu, [getattr(q, split) for q in probs], budget)
            for m in ("dsm", "ev"):
                rec = np.array([mine[c][f"{split}_{m}"] for c in cells], float)
                with np.errstate(invalid="ignore"):
                    gap = np.where(s[m] == rec, 0.0, np.abs(s[m] - rec))
                worst[f"{split}_{m}"] = max(worst.get(f"{split}_{m}", 0.0), float(np.nan_to_num(gap, nan=np.inf).max()))
    bad = sum(int((~np.isfinite(np.array(d["curves"][k], float))).sum()) for k in ("val_dsm", "val_ev", "train_ev"))
    return dict(stack=path.stem, made_by=path.with_suffix(".lock").read_text().split("_")[0], not_finite=bad, **worst)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--budget-gb", type=float, default=20)
    ap.add_argument("--only", default="", help="stacks whose name contains this")
    a = ap.parse_args()
    out, t0 = Path(a.run) / "rescore.csv", time.time()
    done = {r["stack"] for r in csv.DictReader(out.open())} if out.exists() else set()
    for path in sorted((Path(a.run) / "stacks").glob("*.json")):
        if path.stem in done or a.only not in path.stem:
            continue
        r = rescore(path, torch.device(a.device), a.budget_gb * 2 ** 30)
        new = not out.exists()
        with out.open("a", newline="") as fh:
            wr = csv.DictWriter(fh, list(r))
            if new:
                wr.writeheader()
            wr.writerow(r)
        print(f"{r['stack']}: " + " ".join(f"{k} {r[k]:.1e}" for k in ("val_dsm", "val_ev", "test_dsm", "test_ev")) + f" not finite {r['not_finite']}", flush=True)
    rows = list(csv.DictReader(out.open()))
    worst = max(float(r[k]) if np.isfinite(float(r[k])) else np.inf for r in rows for k in ("val_dsm", "val_ev", "test_dsm", "test_ev"))
    print(f"{len(rows)} stacks, largest difference {worst:.2e}, stacks with non-finite curves {sum(int(r['not_finite']) > 0 for r in rows)}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
