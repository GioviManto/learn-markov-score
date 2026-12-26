#!/usr/bin/env python
"""E145 — Figure 5's networks trained properly: seeded initial weights, averaged weights, a longer budget.

E127's gate G1 failed because `e03_baselines._train_select` builds the network before it seeds torch, so the initial
weights differ from run to run (torch seeds its default generator from the clock); the registry had blamed the
processor. The same recipe keeps the last raw weights of a constant-step Adam run, whose noise dominates the loss at
these small excesses. This retrains Figure 5's three networks (E03's architectures, unchanged) on E83's data at all
eleven Hurst indices, in one job, under E80's recipe (`unet_ddpm.train_dsm`: warm-up, averaged weights, batch 128).
The kernels are not rerun: they are float64 and reproduce exactly (E127, G1). The data come from e83_fgn, imported.

Parts
-----
nets    H x seeds x arms x learning rates -> nets.csv, E83's columns plus lr and weight hashes, one row per level
check   H = 0.6, seed 0, every arm, one learning rate, run again -> check.csv (gate G2; submit it on another node type)

PREDECLARED in experiments/registry/E145.json before any cluster run.

    python experiments/e145_fgn_nets_at_best.py --quick --output-dir outputs/E145_quick --workers 3
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e03_baselines as e03  # noqa: E402
import e83_fgn as e83  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402

from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

HURST = (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 0.9)
ARMS = {"transformer": {"d": 32, "heads": 4, "layers": 2},      # E108's, slowest first
        "window": {"radius": 4, "width": 64},
        "mlp": {"hidden": [128, 128]}}
LADDER = tuple(sorted({int(round(2 ** (k / 2))) for k in range(18, 35)}))      # 512 ... 131072, half octaves (E80's)
CHECK = dict(hurst=(0.6,), seeds=(0,), lrs=(1e-3,))

SETTINGS = dict(hurst=HURST, seeds=tuple(range(8)), n_chains=2048, arms=tuple(ARMS), lrs=(3e-3, 1e-3, 3e-4),
                net_checkpoints=LADDER, max_step={"transformer": 65536, "window": 131072, "mlp": 131072},
                batch_size=128, warmup=1000, ema_decay=0.999, grad_clip=1.0,
                n_val=e83.SETTINGS["n_val"], n_test=e83.SETTINGS["n_test"], torch_threads=1)
QUICK = dict(hurst=(0.45, 0.6), seeds=(0,), n_chains=64, lrs=(1e-3,), net_checkpoints=(20, 40), batch_size=16, warmup=5,
             n_val=32, n_test=32)


def state_hash(state) -> str:
    return hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for v in state.values())).hexdigest()[:16]


def dsm_excess(pairs, m: int) -> float:
    """DSM loss above the Bayes loss, the mean over the twelve levels of Delta_t |s - s*|^2 per site (E89's formula)."""
    return float(np.mean([alpha_delta(t)[1] * e / (m * e83.N_SITES) for t, (e, _) in zip(e83.T_SCHEDULE, pairs)]))


def build(arm: str, seed_init: int):
    """The arm's network. Its initial weights depend on `seed_init` only, whatever this process ran before."""
    import torch

    from markov_score import nn_torch as nt
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed_init)
        return nt.build(arm, e83.N_SITES, **ARMS[arm])


def fit(cfg, A, val, H, seed, arm, lr):
    """Train under E80's recipe; keep the averaged weights with the lowest DSM loss on the validation bundle."""
    import torch

    from markov_score import nn_torch as nt
    from markov_score import unet_ddpm as ud
    torch.set_num_threads(int(cfg["torch_threads"]))
    key = (arm, H, seed, len(A), lr)
    model = build(arm, int(rng_for("e145-init", *key).integers(0, 2 ** 31 - 1)))
    init_hash = state_hash(model.state_dict())
    ck = tuple(int(c) for c in cfg["net_checkpoints"] if c <= cfg["max_step"][arm])
    dcfg = ud.DSMConfig(steps=max(ck), batch_size=int(cfg["batch_size"]), lr=float(lr), warmup=int(cfg["warmup"]),
                        grad_clip=float(cfg["grad_clip"]), ema_decay=float(cfg["ema_decay"]), checkpoints=ck,
                        seed=int(rng_for("e145-train", *key).integers(0, 2 ** 31 - 1)), device="cpu")
    t0 = time.perf_counter()
    saved = ud.train_dsm(model, A, e83.T_SCHEDULE, dcfg)
    wall = time.perf_counter() - t0

    def pairs(bundle):
        return [e03._sq(ud.posterior_mean(model, X, t), m_ref, X, t, e03.REGIONS["all"]) for t, (X, m_ref) in bundle.items()]

    curve = {}
    for step in sorted(saved):
        model.load_state_dict(saved[step])
        curve[step] = dsm_excess(pairs(val), len(val[e83.T_SCHEDULE[0]][0]))
    best = min(curve, key=curve.get)
    model.load_state_dict(saved[best])
    info = {"lr": float(lr), "checkpoint": int(best), "at_cap": int(best == max(saved)), "val_excess": float(curve[best]),
            "n_params": int(nt.n_params(model)), "wall": wall, "init_hash": init_hash, "weights_hash": state_hash(saved[best]),
            "val_curve": ";".join(f"{k}:{v:.6e}" for k, v in sorted(curve.items()))}
    return pairs, saved[best], info


def _cell(args):
    cfg, out, H, seed, arm, lr = args
    n = int(cfg["n_chains"])
    val, test = e83.bundle(cfg, "val", H, seed), e83.bundle(cfg, "test", H, seed)
    A = e83.sample(H, rng_for("e83-train", H, seed, n), n)
    base = {"hurst": H, "seed": seed, "n_chains": n, "val_bundle": e03._bundle_hash(val),
            "test_bundle": e03._bundle_hash(test), "train_hash": hashlib.sha256(A.tobytes()).hexdigest()[:16], "arm": arm}
    pairs, state, info = fit(cfg, A, val, H, seed, arm, lr)
    scored = pairs(test)
    pooled = e03._risk(scored)
    weights = ensure_dir(Path(out) / "weights")
    np.savez(weights / f"{_key(args)}.npz", **{k: v.numpy() for k, v in state.items()})
    excess = dsm_excess(scored, int(cfg["n_test"]))
    print(f"  [E145] H={H:.2f} seed={seed} {arm:11s} lr={lr:g} excess={excess:.3e} ck={info['checkpoint']} "
          f"{info['wall'] / 60:.1f} min", flush=True)
    return [{**base, "t": t, "sq_err": e, "sq_ref": r, "risk_level": float(np.sqrt(e / r)) if r > 0 else np.nan,
             "risk_pooled": pooled, "excess": excess, "failed": 0, **info} for t, (e, r) in zip(e83.T_SCHEDULE, scored)]


def _key(cell) -> str:
    _, _, H, seed, arm, lr = cell
    return f"H{H:.2f}_s{seed}_{arm}_lr{lr:g}"


def _run(cfg, out, workers, name):
    cells = [(cfg, str(out), H, s, a, lr) for a in cfg["arms"] for lr in cfg["lrs"] for H in cfg["hurst"] for s in cfg["seeds"]]
    print(f"  {name}: {len(cells)} cells", flush=True)
    write_csv(Path(out) / f"{name}.csv", run_cells(cells, _cell, workers, out, f"{name}.csv", key=_key))


def main() -> None:
    parser = experiment_parser("e145_fgn_nets_at_best", "Figure 5's networks with seeded, averaged weights and a longer budget")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    parts = {"nets": ("the three networks at every H", lambda o: _run(cfg, o, args.workers, "nets")),
             "check": ("H = 0.6, seed 0 again (gate G2)", lambda o: _run({**cfg, **CHECK}, o, args.workers, "check"))}
    if args.list_parts:
        print("\n".join(parts))
        return
    selected = select_parts(parts, args.only)
    if len(selected) > 1 and not args.quick:            # the check must be an independent run in its own folder
        raise SystemExit("run one part per output folder: --only nets or --only check")
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected) if args.only else "all"
    resolved = {"n_sites": e83.N_SITES, "t_schedule": list(e83.T_SCHEDULE), "quick": args.quick, "parts": list(selected),
                "overrides": args.set, "architectures": ARMS, **cfg}
    write_json(out / f"params_{tag}.json", json.loads(json.dumps({**resolved, **provenance(resolved)}, default=str)))
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(out)


if __name__ == "__main__":
    main()
