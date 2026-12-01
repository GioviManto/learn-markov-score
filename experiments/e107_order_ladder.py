#!/usr/bin/env python
"""E107 part A -- the window CNN's radius ladder on fractional Gaussian noise, against the closed-form order-k floors.

E105's chains and tags (d = 32, E83's draws), the window CNN of E03/E83 at radius r in (1, 2, 8, 16); radius 4 is E83's and
E105's window arm (reused). Part B (the three-lag neural kernel) has its own amendment and code.

PREDECLARED in experiments/registry/E107.json (G1-G4, P1-P8, D1-D3) before this file was written.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e03_baselines as e03  # noqa: E402
import e62_second_order as e62  # noqa: E402
import e105_fgn_kernels as e105  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score.utils import ensure_dir, write_csv, write_json  # noqa: E402

T_SCHEDULE, D = e105.T_SCHEDULE, e105.D_MAIN
SETTINGS = dict(e105.SETTINGS, radii=(16, 8, 2, 1), sizes_a=(8192, 2048, 512), only_radius="", only_n="")
QUICK = dict(e105.QUICK, radii=(1, 2), sizes_a=(32,))


def cells(cfg):
    out = [(H, s, n, r) for r in cfg["radii"] for n in cfg["sizes_a"] for H in cfg["hurst"] for s in cfg["seeds"]]
    if cfg.get("only_radius"):
        out = [c for c in out if str(c[3]) in set(str(cfg["only_radius"]).split(","))]
    if cfg.get("only_n"):
        out = [c for c in out if str(c[2]) in set(str(cfg["only_n"]).split(","))]
    return out


def _cell(args):
    cfg, (H, seed, n, r) = args
    import torch
    torch.set_num_threads(int(cfg["torch_threads"]))
    e03.N_SITES = D
    e03.REGIONS["all"] = slice(0, D)
    val, test = e105.bundle(cfg, "val", H, seed, D), e105.bundle(cfg, "test", H, seed, D)
    base = {"d": D, "hurst": H, "seed": seed, "n_chains": n, "radius": r, "val_bundle": e03._bundle_hash(val),
            "test_bundle": e03._bundle_hash(test)}
    arm = f"window_r{r}"
    A = e105.sample(H, e105.rng_for("e83-train", H, seed, n), n, D)
    net = cfg["nets"]["window"]
    hp = dict(net["hp"], radius=int(r))
    den, info = e03._train_select(cfg, "window", hp, net["lr"], net["mode"], A, val, seed, 0)
    rows = e62._rows(base, arm, e03._eval(den, test, "all"), info)
    print(f"  [E107] H={H:.2f} seed={seed} n={n:>5} radius={r:>2} pooled={rows[0]['risk_pooled']:.4f}", flush=True)
    return rows


def part_radius(cfg, out, workers):
    cs = [(cfg, c) for c in cells(cfg)]
    print(f"  radius ladder: {len(cs)} cells", flush=True)
    write_csv(Path(out) / "arms.csv", run_cells(cs, _cell, workers, out, "arms.csv",
                                                key=lambda c: f"H{c[1][0]:.2f}_s{c[1][1]}_n{c[1][2]}_r{c[1][3]}"))


def main() -> None:
    parser = experiment_parser("e107_order_ladder", "window CNN radius ladder on fGn against the order-k floors")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"radius": ("window CNN radius ladder", lambda c, o: part_radius(c, o, w))}
    if args.list_parts:
        print("\n".join(parts)); return
    selected = select_parts(parts, args.only)
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected) if args.only else "all"
    resolved = {"n_sites": D, "t_schedule": list(T_SCHEDULE), "quick": args.quick, "parts": list(selected),
                "overrides": args.set, **cfg}
    write_json(out / f"params_{tag}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(cfg, out)


if __name__ == "__main__":
    main()
