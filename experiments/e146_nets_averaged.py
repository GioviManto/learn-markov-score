#!/usr/bin/env python
"""E146 — the explainer's other network comparisons, with seeded initial weights and averaged weights.

E145 redoes Figure 5's networks; this does the hairpin at 16 forces (E128), calcium (E96), the hybrids (E100) and the
memorization networks (E117/E120/E121). Data, windows, noise and architectures are theirs, imported.

Parts
-----
nets    hairpin and calcium networks under E145's recipe (E80's trainer, three learning rates) -> nets.csv
ref     their linear denoiser again (gate G1: the same windows and noise)                      -> ref.csv
hybrid  E100's cells; the same training runs, the running average of the weights is kept       -> hybrid.csv, gen/
memo    E120's cells; the same training runs, the running average is kept                      -> memo.csv, arrays/
check   one hairpin and one calcium cell per network, run again (gate G2, a separate job)      -> check.csv

PREDECLARED in experiments/registry/E146.json before this file was written.

    python experiments/e146_nets_averaged.py --quick --output-dir outputs/E146_quick --workers 4
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e88_spikefinder as e88  # noqa: E402
import e96_spikefinder_arms as e96  # noqa: E402  (extends e88.NET_HP)
import e98_hairpin as e98  # noqa: E402
import e100_calcium_residual as e100  # noqa: E402
import e120_nn_distributions as e120  # noqa: E402
import e128_hairpin_forces as e128  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from e145_fgn_nets_at_best import state_hash  # noqa: E402

from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

T_SCHEDULE = e98.T_SCHEDULE
LADDER = tuple(sorted({int(round(2 ** (k / 2))) for k in range(12, 35)}))      # 64 ... 131072, half octaves
SETTINGS = dict(
    families=("hairpin", "calcium"), forces=e128.FORCES, hairpin_sizes=(934, 32), hairpin_seeds=tuple(range(8)),
    hairpin_nets=("transformer", "window", "mlp"), calcium_sets=tuple(range(1, 11)), calcium_sizes=(512, 16),
    calcium_seeds=(0, 1, 2, 3), calcium_nets=("transformer", "bigru", "window", "mlp"), lrs=(3e-3, 1e-3, 3e-4),
    ladder=LADDER, cap_small=16384, small_n=32, cap={"transformer": 65536, "bigru": 65536, "window": 131072, "mlp": 131072},
    batch_size=128, warmup=1000, ema_decay=0.999, grad_clip=1.0, torch_threads=1,
    hybrid_families={"calcium": (16, 512), "fgn": (2048,)}, hybrid_arms=("hybrid_bigru", "hybrid_window", "base"),
    memo_sizes={"laplace": (2048, 512, 128, 32), "hairpin": (256, 64, 16)}, memo_seeds=(0, 1, 2, 3),
    memo_nets=("transformer", "window", "mlp"), raw_cells=(("laplace", 32, 0),), e98_overrides={}, e96_overrides={},
    e100_overrides={}, e120_overrides={})
QUICK = dict(forces=(13.24,), hairpin_sizes=(32,), hairpin_seeds=(0,), calcium_sets=(7,), calcium_sizes=(16,),
             calcium_seeds=(0,), lrs=(1e-3,), ladder=(10, 20), cap_small=20, batch_size=16, warmup=5,
             hybrid_families={"calcium": (16,)}, memo_sizes={"laplace": (32,)}, memo_seeds=(0,),
             e98_overrides=dict(n_rep_val=1, n_rep_test=1), e96_overrides=dict(n_val=48, n_test=64),
             e100_overrides=dict(e100.QUICK), e120_overrides={k: v for k, v in e120.QUICK.items() if k not in ("sizes", "seeds")})


# ============================================================================================ the average of the weights

class Average:
    """Running average of a model's weights with E80's ramp; decay 0 is the raw weights."""

    def __init__(self, model, decay: float):
        self.decay = float(decay)
        self.state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def update(self, model, step: int) -> None:
        import torch
        keep = min(self.decay, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for k, v in model.state_dict().items():
                self.state[k].lerp_(v, 1.0 - keep) if v.is_floating_point() else self.state[k].copy_(v)

    def copy(self) -> dict:
        return {k: v.detach().cpu().clone() for k, v in self.state.items()}


def train_net_averaged(decay: float):
    """nn_torch.train's DSM loop, step for step, returning the averaged weights (tested equal to it at decay 0)."""
    def train(model, A, cfg, X_noisy_groups=None):
        import torch
        from markov_score import nn_torch as nt
        assert cfg.loss == "dsm" and X_noisy_groups is None
        torch.manual_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        avg, saved = Average(model, decay), {}
        model.train()
        for step in range(1, cfg.steps + 1):
            a, x, z, t, alpha, delta = nt._draw_batch(A, cfg, rng)
            loss = nt.dsm_loss(model, a, x, z, t, alpha, delta, cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            avg.update(model, step)
            if step in cfg.checkpoints:
                saved[step] = avg.copy()
        return saved
    return train


def train_hybrid_averaged(decay: float):
    """e100.train's loop, step for step, returning the averaged weights (tested equal to it at decay 0)."""
    def train(model, A, S, base, cfg, seed_key):
        import torch
        steps, seed = max(cfg["hybrid_checkpoints"]), int(rng_for("e100-train", *seed_key).integers(0, 2 ** 31 - 1))
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        opt = torch.optim.Adam(model.parameters(), lr=float(cfg["nets"][e100.HYBRID_ARCH[seed_key[0]]]["lr"]))
        avg = Average(model, decay)
        saved = {0: avg.copy()}
        model.train()
        for step in range(1, steps + 1):
            idx = rng.integers(0, len(A), size=min(int(cfg["batch_size"]), len(A)))
            t_np = rng.choice(e100.T_SCHEDULE, size=len(idx)).astype(float)
            z_np = rng.standard_normal((len(idx), A.shape[1]))
            x_np = np.exp(-t_np)[:, None] * A[idx] + np.sqrt(1.0 - np.exp(-2.0 * t_np))[:, None] * z_np
            x, e, z = (torch.as_tensor(a, dtype=torch.float32) for a in (x_np, base(x_np, t_np, S[idx]), z_np))
            loss = ((e + model(x, e, torch.as_tensor(t_np, dtype=torch.float32)) - z) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            opt.step()
            avg.update(model, step)
            if step in cfg["hybrid_checkpoints"]:
                saved[step] = avg.copy()
        return saved
    return train


# ============================================================================================ networks on the data sets

def hairpin_cfg(cfg, force):
    return e128.cfg_at(dict(e128.SETTINGS, **cfg["e98_overrides"]), force)


def calcium_cfg(cfg):
    return dict(e96.SETTINGS, **cfg["e96_overrides"])


def windows(cfg, fam, key, seed, n):
    """(training windows, (validation windows, noise), (test windows, noise), architecture table) of E128 or E96."""
    if fam == "hairpin":
        c = hairpin_cfg(cfg, key)
        data = e98.load(c)
        return e98.train_set(c, data, seed, n), e98.scored(c, data, "val", seed), e98.scored(c, data, "test", seed), e98.NET_HP
    c = calcium_cfg(cfg)
    sp = e88.split(c, key, seed, e88.load_dataset(c, key))
    Wv, Wt = sp["val"][0], sp["test"][0]
    return (e88.train_set(c, key, seed, n, sp)[0], (Wv, e88.noises("e88-val-noise", key, seed, Wv.shape)),
            (Wt, e88.noises("e88-test-noise", key, seed, Wt.shape)), e88.NET_HP)


def dsm_levels(model, W, xi) -> dict:
    """E98's and E88's test DSM: per level, the mean over sites of (z - z_hat)^2."""
    from markov_score import unet_ddpm as ud
    out = {}
    for t in T_SCHEDULE:
        al, de = alpha_delta(t)
        Y = al * W + math.sqrt(de) * xi[t]
        out[t] = float(((xi[t] - (Y - al * ud.posterior_mean(model, Y, t)) / math.sqrt(de)) ** 2).mean())
    return out


def _net_cell(args):
    import torch
    from markov_score import nn_torch as nt
    from markov_score import unet_ddpm as ud
    cfg, fam, key, seed, n, arm, lr = args
    torch.set_num_threads(int(cfg["torch_threads"]))
    W, val, test, table = windows(cfg, fam, key, seed, n)
    tag = (fam, key, seed, n, arm, lr)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(rng_for("e146-init", *tag).integers(0, 2 ** 31 - 1)))
        model = nt.build(arm, W.shape[1], **table[arm][0])
    init_hash = state_hash(model.state_dict())
    cap = int(cfg["cap_small"]) if n <= int(cfg["small_n"]) else int(cfg["cap"][arm])
    ck = tuple(int(c) for c in cfg["ladder"] if c <= cap)
    dcfg = ud.DSMConfig(steps=max(ck), batch_size=int(cfg["batch_size"]), lr=float(lr), warmup=int(cfg["warmup"]),
                        grad_clip=float(cfg["grad_clip"]), ema_decay=float(cfg["ema_decay"]), checkpoints=ck, device="cpu",
                        seed=int(rng_for("e146-train", *tag).integers(0, 2 ** 31 - 1)))
    t0 = time.time()
    saved = ud.train_dsm(model, W, T_SCHEDULE, dcfg)
    curve = {}
    for step in sorted(saved):
        model.load_state_dict(saved[step])
        curve[step] = float(np.mean(list(dsm_levels(model, *val).values())))
    best = min(curve, key=curve.get)
    model.load_state_dict(saved[best])
    per = dsm_levels(model, *test)
    row = dict(family=fam, key=key, seed=seed, n=n, n_train=len(W), arm=arm, lr=float(lr), checkpoint=best,
               at_cap=int(best == max(saved)), val=curve[best], test=float(np.mean(list(per.values()))),
               n_params=int(nt.n_params(model)), init_hash=init_hash, weights_hash=state_hash(saved[best]),
               levels=";".join(f"{t:g}:{v:.8g}" for t, v in per.items()),
               val_curve=";".join(f"{a}:{b:.6f}" for a, b in sorted(curve.items())), wall=time.time() - t0, failed=0)
    print(f"  [E146] {fam} {key} s={seed} n={n} {arm:11s} lr={lr:g} test={row['test']:.4f} ck={best} {row['wall'] / 60:.1f} min",
          flush=True)
    return [row]


def _net_key(c):
    return f"{c[1]}_{c[2]}_s{c[3]}_n{c[4]}_{c[5]}_lr{c[6]:g}"


def net_cells(cfg):
    out = []
    keys = {"hairpin": cfg["forces"], "calcium": cfg["calcium_sets"]}
    for big in (0, 1):                                             # the long fits first
        for fam in cfg["families"]:
            for n in sorted(cfg[f"{fam}_sizes"], reverse=True)[big:big + 1]:
                out += [(cfg, fam, k, s, n, a, lr) for a in cfg[f"{fam}_nets"] for lr in cfg["lrs"] for k in keys[fam]
                        for s in cfg[f"{fam}_seeds"]]
    return out


def part_nets(cfg, out, workers, name="nets"):
    cells = net_cells(cfg)
    print(f"  {name}: {len(cells)} cells", flush=True)
    write_csv(Path(out) / f"{name}.csv", run_cells(cells, _net_cell, workers, out, f"{name}.csv", key=_net_key))


def part_check(cfg, out, workers):
    part_nets(dict(cfg, forces=(13.24,), hairpin_sizes=(32,), hairpin_seeds=(0,), calcium_sets=(7,), calcium_sizes=(16,),
                   calcium_seeds=(0,), lrs=(1e-3,)), out, workers, "check")


def _ref_cell(args):
    cfg, fam, key, seed = args
    rows = e98._ref_cell((hairpin_cfg(cfg, key), seed)) if fam == "hairpin" else e96._ref_cell((calcium_cfg(cfg), key, seed))
    return [dict(family=fam, key=key, seed=seed, test=r["value"]) for r in rows if r["level"] == -1]


def part_ref(cfg, out, workers):
    cells = [(cfg, "hairpin", f, s) for f in cfg["forces"] for s in cfg["hairpin_seeds"]]
    cells += [(cfg, "calcium", k, s) for k in cfg["calcium_sets"] for s in cfg["calcium_seeds"]]
    write_csv(Path(out) / "ref.csv", run_cells(cells, _ref_cell, workers, out, "ref.csv",
                                               key=lambda c: f"{c[1]}_{c[2]}_s{c[3]}"))


# ============================================================================================ hybrids and memorization

def _hybrid_cell(args):
    cfg, *cell, out = args
    e100.train = train_hybrid_averaged(cfg["ema_decay"])           # per worker process
    return e100._cell((dict(e100.SETTINGS, **cfg["e100_overrides"]), *cell, out))


def part_hybrid(cfg, out, workers):
    c = dict(e100.SETTINGS, **cfg["e100_overrides"])
    cells = []
    for fam, sizes in cfg["hybrid_families"].items():
        keys, seeds = (c["calcium_sets"], c["calcium_seeds"]) if fam == "calcium" else (c["fgn_hurst"], c["fgn_seeds"])
        cells += [(cfg, fam, k, s, int(n), a, str(out)) for n in sizes for a in cfg["hybrid_arms"] for k in keys for s in seeds]
    cells.sort(key=lambda x: (x[5] == "base", -x[4] if x[1] == "calcium" else 0))              # calcium n = 512 is slowest
    print(f"  hybrid: {len(cells)} cells", flush=True)
    write_csv(Path(out) / "hybrid.csv", run_cells(cells, _hybrid_cell, workers, out, "hybrid.csv",
                                                  key=lambda x: f"{x[1]}_{x[2]}_s{x[3]}_n{x[4]}_{x[5]}"))


def _memo_cell(args):
    from markov_score import nn_torch as nt
    cfg, ds, n, seed, arm, weights, out = args
    c = dict(e120.SETTINGS, **cfg["e120_overrides"])
    original = nt.train
    nt.train = train_net_averaged(cfg["ema_decay"] if weights == "averaged" else 0.0)
    try:
        rows = e120._task((c, ds, n, seed, arm, str(Path(out) / weights)))
    finally:
        nt.train = original
    return [{**r, "weights": weights} for r in rows]


def part_memo(cfg, out, workers):
    cells = [(cfg, ds, n, s, a, "averaged", str(out)) for a in cfg["memo_nets"] for ds, sizes in cfg["memo_sizes"].items()
             for n in sizes for s in cfg["memo_seeds"]]
    cells += [(cfg, ds, n, s, a, "raw", str(out)) for ds, n, s in cfg["raw_cells"] for a in cfg["memo_nets"]]
    print(f"  memo: {len(cells)} cells", flush=True)
    write_csv(Path(out) / "memo.csv", run_cells(cells, _memo_cell, workers, out, "memo.csv",
                                                key=lambda c: f"{c[1]}_n{c[2]}_s{c[3]}_{c[4]}_{c[5]}"))


def main() -> None:
    parser = experiment_parser("e146_nets_averaged", "Hairpin, calcium, hybrid and memorization networks with averaged weights")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"ref": ("the linear denoiser again (gate G1)", lambda o: part_ref(cfg, o, w)),
             "nets": ("hairpin and calcium networks", lambda o: part_nets(cfg, o, w)),
             "hybrid": ("kernel plus network", lambda o: part_hybrid(cfg, o, w)),
             "memo": ("memorization networks", lambda o: part_memo(cfg, o, w)),
             "check": ("one cell per network again (gate G2)", lambda o: part_check(cfg, o, w))}
    if args.list_parts:
        print("\n".join(parts))
        return
    selected = select_parts(parts, args.only)
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected) if args.only else "all"
    resolved = {"quick": args.quick, "parts": list(selected), "overrides": args.set, "t_schedule": list(T_SCHEDULE), **cfg}
    write_json(out / f"params_{tag}.json", json.loads(json.dumps({**resolved, **provenance(resolved)}, default=str)))
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(out)


if __name__ == "__main__":
    main()
