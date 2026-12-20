#!/usr/bin/env python
"""E132 — a readable global correction: the kernel's BP score plus a linear filter over the whole window.

    eps_hat(x, t)_k = eps_BP(x, t)_k + sum_{|j| <= R} w_j(t) x_{k+j}          (zero padding at the window's ends)

w(t) is one filter of 2R + 1 weights per training level (R = 31: the whole 32-site window), linearly interpolated in
log t between the twelve levels and held constant outside 0.05-3; it starts at zero, so before training the hybrid is
the kernel. For Gaussian data the exact noise prediction is linear in x, so on fGn this is the form of the exact
correction; its weights can be plotted lag by lag.

Training, data, bundles, metrics, selection and generation are E100's, called from e100_calcium_residual (the linear
filter is registered there as arch 'linear' for E100's training recipe, lr 1e-3).

Panels
------
A   E100's cells (fGn H 0.6/0.7/0.8 with E83's first kernel; the hairpin; calcium), arm hybrid_linear only: compared
    with E100's frozen base, hybrid_window and hybrid_bigru rows.
B   Jerome's range: fGn H 0.4-0.6, n 2048, seeds 0-7, base = E129's direct (maximum-likelihood) energy kernel rebuilt
    from its frozen theta (outputs/E132_inputs/e129_fgn_direct.csv), first site N(0, 1) as E129; arms base,
    hybrid_linear and hybrid_bigru.
Calcium is not generated here (E131 first decides whether the sampler's start is right on calcium).

PREDECLARED in experiments/registry/E132.json (G1-G4, P1-P5, R1, D1-D4) before this file was written.

    python experiments/e132_linear_correction.py --quick --output-dir outputs/E132_quick --workers 2
"""
from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e03_baselines as e03  # noqa: E402
import e83_fgn as e83  # noqa: E402
import e100_calcium_residual as e100  # noqa: E402
import e129_marc_benchmarks as e129  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score import hybrid  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
E129_DIRECT = ROOT / "outputs" / "E132_inputs" / "e129_fgn_direct.csv"
T_SCHEDULE = e100.T_SCHEDULE
e100.HYBRID_ARCH["hybrid_linear"] = "linear"         # E100's train() looks up the learning rate by arch

SETTINGS = dict(
    e100.SETTINGS, nets=dict(e100.SETTINGS["nets"], linear={"hp": {"radius": 31}, "lr": 1e-3}), panels=("A", "B"),
    arms_a=("hybrid_linear",), arms_b=("hybrid_bigru", "hybrid_linear", "base"), b_hurst=(0.4, 0.45, 0.5, 0.55, 0.6),
    b_n=2048, b_seeds=tuple(range(8)))
QUICK = dict(e100.QUICK, b_hurst=(0.6,), b_seeds=(0,), nets=dict(e100.SETTINGS["nets"], linear={"hp": {"radius": 31},
                                                                                                   "lr": 1e-3}))


# ============================================================================================ the linear filter

def linear_correction(radius: int = 31, levels=T_SCHEDULE):
    import torch
    import torch.nn.functional as F
    from torch import nn

    class LinearCorrection(nn.Module):
        """r(x, t)_k = sum_j w_j(t) x_{k+j}, |j| <= radius; w(t) piecewise linear in log t between the levels."""

        def __init__(self):
            super().__init__()
            self.radius = int(radius)
            lv = sorted(float(t) for t in levels)
            self.register_buffer("logt", torch.log(torch.as_tensor(lv, dtype=torch.float32)))
            self.w = nn.Parameter(torch.zeros(len(lv), 2 * self.radius + 1))

        def weights(self, t):
            lt = torch.log(torch.as_tensor(t, dtype=torch.float32)).clamp(self.logt[0], self.logt[-1])
            i = torch.searchsorted(self.logt, lt, right=True).clamp(1, len(self.logt) - 1)
            lam = ((lt - self.logt[i - 1]) / (self.logt[i] - self.logt[i - 1])).unsqueeze(1)
            return (1.0 - lam) * self.w[i - 1] + lam * self.w[i]

        def forward(self, x, e, t):
            W = self.weights(t)                                                     # (B, 2R + 1)
            patches = F.pad(x, (self.radius, self.radius)).unfold(1, 2 * self.radius + 1, 1)   # [b, k, j] = x_{k+j-R}
            return (patches * W[:, None, :]).sum(-1)

    return LinearCorrection()


# ============================================================================================ panel B base

def fgn_b_setup(cfg, H, seed, n):
    """E129's direct energy kernel at (H, seed, n), E83's data and bundles, E100's fGn metric (first site N(0, 1))."""
    from markov_score.energy_kernel import NeuralEnergyKernel
    csv.field_size_limit(sys.maxsize)
    with E129_DIRECT.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if float(r["hurst"]) == H and int(r["seed"]) == seed and int(r["n"]) == n]
    if len(rows) != 1:
        raise SystemExit(f"E132_inputs has {len(rows)} E129 direct kernels for H={H} seed={seed} n={n}")
    r = rows[0]
    c = cfg["e83"]
    hw, gs, hid = e129.SETTINGS["e_half_width"], int(e129.SETTINGS["e_grid_size"]), int(e129.SETTINGS["energy_hidden"])
    kern = NeuralEnergyKernel.from_theta([float(x) for x in r["theta"].split(";")], hid, hw)
    grid, w = make_grid(hw, gs)
    lk = kern.log_transition_matrix(grid)
    val, test = e83.bundle(c, "val", H, seed), e83.bundle(c, "test", H, seed)
    A = e83.sample(H, rng_for("e83-train", H, seed, n), n)

    def metric(model, bundle):
        pairs = []
        for t, (X, m_ref) in bundle.items():
            al, de = alpha_delta(t)
            e = e100.eps_bp(grid, w, lk, None, X, t, 0.0)
            pm = (X - math.sqrt(de) * e100.eps_hat(model, X, t, e)) / al
            pairs.append(e03._sq(pm, m_ref, X, t, e03.REGIONS["all"]))
        return float(e03._risk(pairs))

    return dict(grid=grid, w=w, lk=lk, mu=None, A=A, S=np.zeros(len(A)), val=lambda m: metric(m, val),
                test=lambda m: metric(m, test), sigma_gen=0.0,
                info=dict(frozen_metric=float(r["test_risk"]), base_checkpoint=int(r["checkpoint"]),
                          val_bundle=e03._bundle_hash(val), test_bundle=e03._bundle_hash(test),
                          frozen_val_bundle=r["val_bundle"], frozen_test_bundle=r["test_bundle"]))


# ============================================================================================ cells

def build(cfg, arm, fam, key, seed, n):
    if arm == "hybrid_linear":
        return linear_correction(int(cfg["nets"]["linear"]["hp"]["radius"]))
    arch = e100.HYBRID_ARCH[arm]
    return hybrid.build(arch, int(rng_for("e100-init", arm, fam, key, seed, n).integers(0, 2 ** 31 - 1)),
                        **cfg["nets"][arch]["hp"])


def _cell(args):
    cfg, panel, fam, key, seed, n, arm, out = args
    import torch
    torch.set_num_threads(int(cfg["torch_threads"]))
    t0 = time.time()
    D = fgn_b_setup(cfg, key, seed, n) if panel == "B" else e100.SETUP[fam](cfg, key, seed, n)
    base = dict(panel=panel, family=fam, key=key, seed=seed, n=n, arm=arm, **D["info"])
    model, info = None, {}
    if arm != "base":
        model = build(cfg, arm, fam, key, seed, n)
        bfn = lambda X, t, s: e100.eps_bp(D["grid"], D["w"], D["lk"], D["mu"], X, t, s)  # noqa: E731
        saved = e100.train(model, D["A"], D["S"], bfn, cfg, (arm, fam, key, seed, n))
        curve = {}
        for step in sorted(saved):
            model.load_state_dict(saved[step])
            curve[step] = D["val"](model)
        model.load_state_dict(saved[0])
        info["test_ckpt0"] = D["test"](model)
        best = min(curve, key=curve.get)
        model.load_state_dict(saved[best])
        info.update(checkpoint=int(best), at_cap=int(best == max(saved)), val=float(curve[best]),
                    n_params=int(hybrid.n_params(model)), val_curve=";".join(f"{a}:{b:.6f}" for a, b in sorted(curve.items())))
        if arm == "hybrid_linear":
            info.update(radius=int(model.radius), levels=";".join(f"{t:.6g}" for t in sorted(T_SCHEDULE)),
                        filter=";".join(f"{x:.6g}" for x in model.w.detach().double().numpy().ravel()))
    row = {**base, **info, "test": D["test"](model), "fit_wall": time.time() - t0}
    if fam in ("fgn", "hairpin"):
        t1 = time.time()
        Y, g = e100.generate(cfg, fam, D, model, (key, seed, n))
        row.update(g, gen_wall=time.time() - t1)
        np.save(ensure_dir(Path(out) / "gen") / f"{panel}_{fam}_{key}_s{seed}_n{n}_{arm}.npy", Y.astype(np.float32))
    print(f"  [E132] {panel} {fam} {key} s={seed} n={n} {arm:13s} test={row['test']:.5f} "
          f"frozen={D['info']['frozen_metric']:.5f} ck={row.get('checkpoint', '-')} ({time.time() - t0:.0f}s)", flush=True)
    return [row]


def cells_of(cfg, out) -> list:
    cells = []
    if "A" in cfg["panels"]:
        for arm in cfg["arms_a"]:
            if "calcium" in cfg["families"]:
                cells += [(cfg, "A", "calcium", int(k), s, int(n), arm, str(out)) for n in cfg["calcium_sizes"]
                          for k in cfg["calcium_sets"] for s in cfg["calcium_seeds"]]
            if "fgn" in cfg["families"]:
                cells += [(cfg, "A", "fgn", float(H), s, int(n), arm, str(out)) for n in cfg["fgn_sizes"]
                          for H in cfg["fgn_hurst"] for s in cfg["fgn_seeds"]]
            if "hairpin" in cfg["families"]:
                cells += [(cfg, "A", "hairpin", 0, s, int(n), arm, str(out)) for n in cfg["hairpin_sizes"]
                          for s in cfg["hairpin_seeds"]]
    if "B" in cfg["panels"]:
        cells += [(cfg, "B", "fgn", float(H), int(s), int(cfg["b_n"]), arm, str(out)) for arm in cfg["arms_b"]
                  for H in cfg["b_hurst"] for s in cfg["b_seeds"]]
    return cells


def part_cells(cfg, out, workers) -> None:
    cells = cells_of(cfg, out)
    print(f"  cells: {len(cells)}", flush=True)
    write_csv(Path(out) / "e132.csv", run_cells(cells, _cell, workers, out, "e132.csv",
                                                key=lambda c: f"{c[1]}_{c[2]}_{c[3]}_s{c[4]}_n{c[5]}_{c[6]}"))


def main() -> None:
    parser = experiment_parser("e132_linear_correction", "The kernel's BP score plus a linear filter")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"cells": ("linear hybrids (panel A: E100's cells; panel B: fGn H 0.4-0.6)", lambda c, o: part_cells(c, o, w))}
    if args.list_parts:
        print("\n".join(parts)); return
    selected = select_parts(parts, args.only)
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected) if args.only else "all"
    resolved = {"quick": args.quick, "parts": list(selected), "overrides": args.set,
                **{k: v for k, v in cfg.items() if k != "e83"}}
    write_json(out / f"params_{tag}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(cfg, out)


if __name__ == "__main__":
    main()
