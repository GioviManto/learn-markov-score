#!/usr/bin/env python
"""E147 — every network behind the paper's figures, trained under one rule.

Data, seeds, validation and test sequences are those of the experiments behind the figures, imported. Every network is
trained with averaged weights at three sizes and three learning rates, many at once on a GPU
(markov_score.stacked_nets); the lowest validation loss chooses size, learning rate and checkpoint.

Parts
-----
prep      CPU: training sets, validation and test bundles -> bundles/, and the references of gate G1 -> ref.csv
train     GPU: one stack at a time -> stacks/<stack>.csv (one row per network) and weights/<stack>.pt. Several jobs may
          share the folder: a stack is claimed by a lock file, and a finished one is skipped.
merge     every stack's rows -> nets.csv, once all stacks are there
rescore   CPU: the saved weights through nn_torch's own modules (gate G2) -> rescore.csv

With `--set "extend='FILE'"` only the points listed in FILE are trained, `factor` times longer, from the start (the budget
rule of the registry): {"factor": 4, "points": [[family, key, n, architecture, size], ...]}. The file may also name, per
family, the architectures its points come from ("archs"), for networks that E147 did not train there (E156).

A bundle holds, per noise level, the noisy sequences X and the target Z: the exact noise prediction when the law is known
(the loss is then the excess DSM loss), the noise itself on real data (the loss is the DSM loss).

PREDECLARED in experiments/registry/E147.json before this file was written.

    python experiments/e147_paper_nets.py --quick --output-dir outputs/E147_quick --workers 4
"""
from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from frozen_config import FROZEN  # noqa: E402

from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

T_SCHEDULE = tuple(FROZEN.t_grid)
LADDER = tuple(sorted({int(round(2 ** (k / 2))) for k in range(12, 39)}))              # 64 ... 524288, half octaves
SIZES = {
    "transformer": {"S": {"d": 16, "heads": 4, "layers": 2}, "M": {"d": 32, "heads": 4, "layers": 2},
                    "L": {"d": 64, "heads": 4, "layers": 2}},
    "window": {"S": {"radius": 2, "width": 32}, "M": {"radius": 4, "width": 64}, "L": {"radius": 8, "width": 128}},
    "mlp": {"S": {"hidden": [32, 32]}, "M": {"hidden": [128, 128]}, "L": {"hidden": [512, 512]}},
    "bigru": {"S": {"hidden": 16}, "M": {"hidden": 32}, "L": {"hidden": 64}},
    "tcn": {"S": {"channels": 16, "dilations": [1, 2, 4, 8]}, "M": {"channels": 32, "dilations": [1, 2, 4, 8]},
            "L": {"channels": 64, "dilations": [1, 2, 4, 8]}},
    "unet": {"S": {"channels": 8}, "M": {"channels": 16}, "L": {"channels": 32}}}
COMPILED = ("transformer", "bigru", "tcn", "unet")              # for the others compiling costs more than it saves
THREE = ("window", "mlp", "transformer")
S8, S4 = tuple(range(8)), tuple(range(4))
HURST = (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 0.9)

# family -> list of (key, n values, seeds); a cell is (family, key, seed, n)
FAMILIES = {
    "synth": [("laplace", (32, 128, 512, 2048, 8192, 32768), S8), ("field", (32, 128, 512, 2048, 8192, 32768), S8),
              ("laplace", (2048,), tuple(range(8, 16)))],
    "laplace03": [("laplace", (32, 128, 512, 2048), S8)],
    "fgn": [(f"{h:.2f}", (2048,), S8) for h in HURST],
    "hairpin": [("13.24", (16, 32, 64, 128, 256), S8)],
    "calcium": [(str(k), (16, 32, 64, 128, 256, 512), S4) for k in range(1, 11)],
    "alanine": [("alanine", (16, 64, 256, 1024, 4096), S8)],
    "long_synth": [("laplace", (32, 2048), S8), ("field", (32, 2048), S8)],
    "long_hairpin": [("13.24", (16, 256), S8)],
    "long_calcium": [(str(k), (16, 512), S4) for k in range(1, 11)],
    "gen_synth": [("laplace", (32, 2048), S8), ("field", (32, 2048), S8)],
    "gen_hairpin": [("13.24", (16, 256), S8)],
    "gen_calcium": [("7", (16, 512), S4)],
    "gen_alanine": [("alanine", (16, 4096), S4)]}
ARCHS = {**{f: THREE for f in FAMILIES}, "laplace03": ("window", "mlp", "unet", "tcn", "bigru", "transformer"),
         "hairpin": THREE + ("bigru",), "calcium": THREE + ("bigru",), "alanine": ("transformer",),
         "gen_alanine": ("transformer",)}

SETTINGS = dict(
    families=("synth", "hairpin", "calcium", "fgn", "alanine", "gen_synth", "gen_hairpin", "gen_calcium", "gen_alanine",
              "laplace03", "long_synth", "long_hairpin", "long_calcium"), sizes=("S", "M", "L"), lrs=(3e-3, 1e-3, 3e-4), ladder=LADDER, batch_size=128, warmup=1000,
    ema_decay=0.999, grad_clip=1.0, t_range=(0.005, 3.0), stack_cells=48, stack_cells_long=16, eval_rows=2_000_000,
    device="auto", compile=True, snapshot_minutes=8.0, max_n=10 ** 9, max_seed=10 ** 9, max_keys=10 ** 9, cap=10 ** 9, lock_hours=20.0,
    source_overrides={}, extend="")
QUICK = dict(families=("synth", "hairpin", "gen_synth"), sizes=("S",), lrs=(1e-3, 3e-4), ladder=(4, 8), batch_size=8, warmup=2,
             compile=False, max_n=32, max_seed=2, stack_cells=2,
             source_overrides=dict(e93=dict(grid_size=101, n_val=16, n_test=16), e98=dict(n_rep_val=1, n_rep_test=1)))


# ============================================================================================ cells and data

def cells_of(cfg, fam):
    out = []
    keys = sorted({k for k, _, _ in FAMILIES[fam]}, key=[k for k, _, _ in FAMILIES[fam]].index)[: int(cfg["max_keys"])]
    for key, ns, seeds in FAMILIES[fam]:
        out += [(fam, key, int(s), int(n)) for n in ns for s in seeds
                if key in keys and n <= int(cfg["max_n"]) and s < int(cfg["max_seed"])]
    return out


def source_of(fam):
    return fam.split("_")[-1] if fam.startswith("gen_") else fam


def eval_name(cell):
    fam, key, seed, _ = cell
    fam = source_of(fam)
    return "eval_alanine_alanine" if fam == "alanine" else f"eval_{fam}_{key}_s{seed}"          # E106's bundles are seed-free


def train_name(cell):
    fam, key, seed, n = cell
    return f"train_{source_of(fam)}_{key}_s{seed}_n{n}"


def _known(bundle):
    """{t: (X, exact posterior mean)} -> X and the exact noise prediction (X - alpha m) / sqrt(Delta), stacked by level."""
    X = np.stack([bundle[t][0] for t in T_SCHEDULE])
    Z = np.stack([(bundle[t][0] - alpha_delta(t)[0] * bundle[t][1]) / np.sqrt(alpha_delta(t)[1]) for t in T_SCHEDULE])
    return X, Z


def _measured(W, xi):
    X = np.stack([alpha_delta(t)[0] * W + np.sqrt(alpha_delta(t)[1]) * xi[t] for t in T_SCHEDULE])
    return X, np.stack([xi[t] for t in T_SCHEDULE])


def _bayes(Z):
    """The Bayes loss 1 - mean Z^2 of a bundle whose target is the exact noise prediction (E89's formula)."""
    return 1.0 - float((Z ** 2).mean())


def _e93_cfg(cfg):
    import e109_generation_paper as e109
    return {**e109.SETTINGS["e93"], **cfg["source_overrides"].get("e93", {})}


def load_train(cfg, cell):
    fam, key, seed, n = cell
    src = source_of(fam)
    if src in ("synth", "long_synth"):
        import e93_alpha_scaling as e93
        c = dict(_e93_cfg(cfg), n_val=2, n_test=2)                          # the training tag does not depend on the bundles
        return e93.make_data(c, key, 128 if src == "long_synth" else 32, seed, n)["A"]
    if src == "laplace03":
        import e03_baselines as e03
        from markov_score.priors import LaplaceAR1
        rng = rng_for("exp31-train", seed, n)
        return np.stack([LaplaceAR1(FROZEN.rho).sample(rng, e03.N_SITES) for _ in range(n)])
    if src == "fgn":
        import e83_fgn as e83
        return e83.sample(float(key), rng_for("e83-train", float(key), seed, n), n)
    if src == "hairpin":
        import e98_hairpin as e98
        c = dict(e98.SETTINGS, **cfg["source_overrides"].get("e98", {}))
        return e98.train_set(c, e98.load(c), seed, n)
    if src == "calcium":
        c, sp = _calcium(cfg, key, seed)
        import e88_spikefinder as e88
        return e88.train_set(c, int(key), seed, n, sp)[0]
    if src == "alanine":
        import e106_real_chains as e106
        return e106.train_set(_e106_cfg(cfg), "alanine", seed, n)
    import e118_table1_d128 as e118
    if src == "long_hairpin":
        return e118.hairpin_data(e118.SETTINGS, seed, n)["W1"]
    return e118.calcium_data(e118.SETTINGS, int(key), seed, n)["W1"]


def _calcium(cfg, key, seed):
    import e88_spikefinder as e88
    import e96_spikefinder_arms as e96
    c = dict(e96.SETTINGS, **cfg["source_overrides"].get("e96", {}))
    return c, e88.split(c, int(key), seed, e88.load_dataset(c, int(key)))


def _e106_cfg(cfg):
    import e106_real_chains as e106
    return dict(e106.SETTINGS, **cfg["source_overrides"].get("e106", {}))


def load_eval(cfg, cell):
    """(validation X, Z), (test X, Z) and the reference row of gate G1."""
    fam, key, seed, n = cell
    src = source_of(fam)
    if src in ("synth", "long_synth"):
        import e93_alpha_scaling as e93
        d = e93.make_data(_e93_cfg(cfg), key, 128 if src == "long_synth" else 32, seed, n)
        val, test = _known(d["val"]), _known(d["test"])
        return val, test, ("bayes", _bayes(test[1]))
    if src == "laplace03":
        import e03_baselines as e03
        import e56_kernel_families as e56
        from markov_score.bp_grid import make_grid
        from markov_score.priors import LaplaceAR1
        grid, w = make_grid(e56.SETTINGS["half_width"], e56.SETTINGS["grid_size"])
        prior = LaplaceAR1(FROZEN.rho)
        lk = prior.log_transition_matrix(grid)
        val = _known(e03._bundle(prior, lk, grid, w, "exp31-val", seed, e56.SETTINGS["n_val"])[1])
        test = _known(e03._bundle(prior, lk, grid, w, "exp31-test", seed, e56.SETTINGS["n_test"])[1])
        return val, test, ("bayes", _bayes(test[1]))
    if src == "fgn":
        import e83_fgn as e83
        val, test = (_known(e83.bundle(e83.SETTINGS, part, float(key), seed)) for part in ("val", "test"))
        return val, test, ("bayes", _bayes(test[1]))
    if src == "hairpin":
        import e98_hairpin as e98
        c = dict(e98.SETTINGS, **cfg["source_overrides"].get("e98", {}))
        data = e98.load(c)
        ref = [r["value"] for r in e98._ref_cell((c, seed)) if r["level"] == -1][0]
        return _measured(*e98.scored(c, data, "val", seed)), _measured(*e98.scored(c, data, "test", seed)), ("lmmse", ref)
    if src == "calcium":
        import e88_spikefinder as e88
        import e96_spikefinder_arms as e96
        c, sp = _calcium(cfg, key, seed)
        Wv, Wt = sp["val"][0], sp["test"][0]
        ref = [r["value"] for r in e96._ref_cell((c, int(key), seed)) if r["level"] == -1][0]
        return (_measured(Wv, e88.noises("e88-val-noise", int(key), seed, Wv.shape)),
                _measured(Wt, e88.noises("e88-test-noise", int(key), seed, Wt.shape)), ("lmmse", ref))
    if src == "alanine":
        import e106_real_chains as e106
        c = _e106_cfg(cfg)
        ref = float(np.mean(list(e106.dsm(e106.lmmse_pm(c, "alanine"), *e106.bundle(c, "alanine", "test", 32)).values())))
        return _measured(*e106.bundle(c, "alanine", "val", 32)), _measured(*e106.bundle(c, "alanine", "test", 32)), ("lmmse", ref)
    import e118_table1_d128 as e118
    d = (e118.hairpin_data(e118.SETTINGS, seed, n) if src == "long_hairpin"
         else e118.calcium_data(e118.SETTINGS, int(key), seed, n))
    val, test = d["val1"], d["test1"]
    return _measured(val[0], val[-1]), _measured(test[0], test[-1]), ("none", float("nan"))


def _prep_cell(args):
    cfg, out, kind, cell = args
    b = ensure_dir(Path(out) / "bundles")
    t0 = time.time()
    if kind == "train":
        np.save(b / f"{train_name(cell)}.npy", np.asarray(load_train(cfg, cell), np.float32))
        return [dict(kind="train", name=train_name(cell), family=source_of(cell[0]), key=cell[1], seed=cell[2], n=cell[3],
                     ref="", value=np.nan, wall=time.time() - t0)]
    (Xv, Zv), (Xt, Zt), (ref, value) = load_eval(cfg, cell)
    np.savez(b / f"{eval_name(cell)}.npz", **{k: np.asarray(v, np.float32) for k, v in
                                              dict(Xv=Xv, Zv=Zv, Xt=Xt, Zt=Zt).items()})
    return [dict(kind="eval", name=eval_name(cell), family=source_of(cell[0]), key=cell[1], seed=cell[2], n=0, ref=ref, value=value,
                 wall=time.time() - t0)]


def part_prep(cfg, out, workers):
    todo, seen = [], set()
    for fam in cfg["families"]:
        for cell in cells_of(cfg, fam):
            for kind, name in (("eval", eval_name(cell)), ("train", train_name(cell))):
                if name not in seen:
                    seen.add(name)
                    todo.append((cfg, str(out), kind, cell))
    todo.sort(key=lambda a: a[2])                                           # the bundles first: they carry the exact BP
    write_csv(Path(out) / "ref.csv", run_cells(todo, _prep_cell, workers, out, "ref.csv",
                                               key=lambda a: eval_name(a[3]) if a[2] == "eval" else train_name(a[3])))


# ============================================================================================ stacks

def extension_of(cfg):
    """(factor, points) of the extension file, (1, None) without one."""
    if not cfg.get("extend"):
        return 1, None
    e = json.loads((Path(__file__).resolve().parents[1] / cfg["extend"]).read_text())      # from the project folder; an absolute path is kept
    return int(e["factor"]), {(f, str(k), int(n), a, s) for f, k, n, a, s in e["points"]}


def archs_of(cfg, fam):
    """The architectures of a family: E147's, or those the extension file names."""
    if not cfg.get("extend"):
        return ARCHS[fam]
    e = json.loads((Path(__file__).resolve().parents[1] / cfg["extend"]).read_text())
    return tuple(e.get("archs", {}).get(fam, ARCHS[fam]))


def cap_of(cfg, arch, n):
    base = 32768 if n <= 128 else 131072 if n <= 4096 else 262144
    return min(int(cfg["cap"]), base * (2 if arch in ("window", "mlp") else 1) * extension_of(cfg)[0])


def ladder_of(cfg, cap):
    """The checkpoints up to `cap`; an extension goes on in half octaves after the ladder's end."""
    out = [int(c) for c in cfg["ladder"]]
    if extension_of(cfg)[1] is not None:
        out += [int(round(2 ** (k / 2))) for k in range(int(round(2 * np.log2(out[-1]))) + 1, 60)]
    return tuple(c for c in out if c <= cap)


def stacks_of(cfg):
    """[(name, architecture, size, cells)]: cells of one family with the same last checkpoint, `stack_cells` at a time."""
    out = []
    factor, points = extension_of(cfg)
    known = {(c[0], c[1], c[3], a, s) for f in cfg["families"] for c in cells_of(cfg, f) for a in archs_of(cfg, f) for s in cfg["sizes"]}
    if points is not None and not points <= known:
        raise SystemExit(f"extension: not in the grid: {sorted(points - known)}")
    for fam in cfg["families"]:
        per = int(cfg["stack_cells_long" if fam.startswith("long_") else "stack_cells"])
        for arch in archs_of(cfg, fam):
            groups = {}
            for cell in cells_of(cfg, fam):
                groups.setdefault(cap_of(cfg, arch, cell[3]), []).append(cell)
            for cap, group in sorted(groups.items()):
                for size in cfg["sizes"]:
                    cells = [c for c in group if points is None or (c[0], c[1], c[3], arch, size) in points]
                    out += [(f"{fam}__{arch}__{size}__c{cap}__{i // per}{'' if points is None else f'__x{factor}'}", arch, size,
                             cells[i: i + per]) for i in range(0, len(cells), per)]
    return out


def build(arch, size, L, ch, seed):
    import torch
    from markov_score import nn_torch as nt
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return nt.Transformer(**SIZES[arch][size], ch=2, pos="rel") if ch == 2 else nt.build(arch, L, **SIZES[arch][size])


class Evaluator:
    """The loss of every network of a stack on its own bundle, per noise level. Bundles may differ in their number of
    sequences (calcium): the shorter ones are padded and the padding does not count."""

    def __init__(self, model, X, Z, which, rows, device):
        import torch
        from markov_score import stacked_nets as sn
        self.f = sn.stacked_forward(model)
        count = [a.shape[1] for a in X]

        def pack(arrays):                                                   # (bundles, levels, N, sites, ...)
            return torch.as_tensor(np.stack([np.pad(a, [(0, 0), (0, max(count) - a.shape[1])] + [(0, 0)] * (a.ndim - 2))
                                             for a in arrays]), device=device)
        self.X, self.Z = pack(X), pack(Z)
        self.real = torch.as_tensor(np.arange(max(count))[None] < np.asarray(count)[:, None], device=device)
        self.which = torch.as_tensor(which, device=device)
        self.rows = max(1, int(rows) // (len(which) * int(np.prod(self.X.shape[3:]))))
        self.t = torch.as_tensor(T_SCHEDULE, dtype=torch.float32, device=device)

    def __call__(self, state):
        import torch
        M, N = len(self.which), self.X.shape[2]
        out = torch.zeros((M, len(self.t)), dtype=torch.float64, device=self.X.device)
        with torch.no_grad():
            for i, t in enumerate(self.t):
                for a in range(0, N, self.rows):
                    x, z = self.X[self.which, i, a: a + self.rows], self.Z[self.which, i, a: a + self.rows]
                    e = self.f(state, x, t.expand(M, x.shape[1])) - z
                    out[:, i] += ((e.double() ** 2).flatten(2).mean(2) * self.real[self.which, a: a + self.rows]).sum(1)
        return (out / self.real[self.which].sum(1)[:, None]).cpu().numpy()


class Snapshot:
    """The state of an unfinished stack, on disk every few minutes, so that a job may run out of time."""

    def __init__(self, path: Path, minutes: float, extra: dict):
        self.path, self.seconds, self.extra, self.last = Path(path), 60.0 * minutes, extra, time.time()

    def load(self):
        import torch
        if not self.path.exists():
            return None
        held = torch.load(self.path, map_location="cpu", weights_only=False)
        for k, v in held.pop("extra").items():
            self.extra[k].clear()
            self.extra[k].update(v)
        print(f"  [E147] {self.path.stem}: continues from step {held['step']}", flush=True)
        return held

    def due(self):
        return time.time() - self.last > self.seconds

    def save(self, held):
        import torch
        tmp = self.path.with_suffix(".tmp")
        torch.save({**held, "extra": self.extra}, tmp)
        os.replace(tmp, self.path)
        self.last = time.time()


def run_stack(cfg, out, name, arch, size, cells, device):
    import torch
    from markov_score import nn_torch as nt
    from markov_score import stacked_nets as sn
    from e145_fgn_nets_at_best import state_hash
    t0 = time.time()
    b = Path(out) / "bundles"
    fam = cells[0][0]
    nets = [(i, lr) for i in range(len(cells)) for lr in cfg["lrs"]]
    data = [np.load(b / f"{train_name(c)}.npy") for c in cells]
    evals = sorted({eval_name(c) for c in cells})
    ev = [np.load(b / f"{e}.npz") for e in evals]
    L, ch = data[0].shape[1], (data[0].shape[2] if data[0].ndim == 3 else 1)
    models = [build(arch, size, L, ch, int(rng_for("e147-init", *cells[i], arch, size, lr).integers(0, 2 ** 31 - 1)))
              for i, lr in nets]
    hashes = [state_hash(m.state_dict()) for m in models]
    which = [evals.index(eval_name(cells[i])) for i, _ in nets]
    val = Evaluator(models[0], [e["Xv"] for e in ev], [e["Zv"] for e in ev], which, cfg["eval_rows"], device)
    test = Evaluator(models[0], [e["Xt"] for e in ev], [e["Zt"] for e in ev], which, cfg["eval_rows"], device)
    cap = cap_of(cfg, arch, cells[0][3])
    ladder = ladder_of(cfg, cap)
    best = dict(val=np.full(len(nets), np.inf), step=np.zeros(len(nets), int), test=np.full((len(nets), len(T_SCHEDULE)), np.nan))
    curves, keep = {}, {}
    snap = Snapshot(ensure_dir(Path(out) / "snapshots") / f"{name}.pt", float(cfg["snapshot_minutes"]),
                    dict(best=best, curves=curves, keep=keep))

    def on_checkpoint(step, state):
        v, te = val(state).mean(1), test(state)
        curves[step] = (v, te.mean(1))
        better = np.isfinite(v) & (v < best["val"])
        best["val"][better], best["step"][better], best["test"][better] = v[better], step, te[better]
        mask = torch.as_tensor(better, device=device)
        for k, p in state.items():
            keep[k] = (p.detach().clone() if k not in keep
                           else torch.where(mask.view(-1, *([1] * (p.dim() - 1))), p, keep[k].to(device)))

    scfg = sn.StackConfig(steps=max(ladder), checkpoints=ladder, batch_size=int(cfg["batch_size"]), warmup=int(cfg["warmup"]),
                          ema_decay=float(cfg["ema_decay"]), grad_clip=float(cfg["grad_clip"]),
                          t_range=tuple(cfg["t_range"]) if fam.startswith("gen_") else None, device=str(device),
                          compile=bool(cfg["compile"]) and str(device).startswith("cuda") and arch in COMPILED,
                          seed=int(rng_for("e147-train", name).integers(0, 2 ** 31 - 1)))
    sn.train_stack(models, data, [i for i, _ in nets], [lr for _, lr in nets], T_SCHEDULE, scfg, on_checkpoint=on_checkpoint,
                   snapshot=snap)
    wall = time.time() - t0
    rows, chosen = [], []
    for i, cell in enumerate(cells):
        mine = [m for m, (j, _) in enumerate(nets) if j == i]
        top = min(mine, key=lambda m: best["val"][m])
        chosen.append(top)
        for m in mine:
            rows.append(dict(family=fam, key=cell[1], seed=cell[2], n=cell[3], arm=arch, size=size, lr=nets[m][1],
                             chosen_lr=int(m == top), checkpoint=int(best["step"][m]), at_cap=int(best["step"][m] == max(ladder)),
                             val=best["val"][m], test=float(best["test"][m].mean()), n_params=int(nt.n_params(models[0])),
                             init_hash=hashes[m], stack=name, device=str(device), stack_wall=wall,
                             levels=";".join(f"{v:.8g}" for v in best["test"][m]),
                             val_curve=";".join(f"{s}:{curves[s][0][m]:.6e}" for s in sorted(curves)),
                             test_curve=";".join(f"{s}:{curves[s][1][m]:.6e}" for s in sorted(curves))))
    sel = torch.as_tensor(chosen, device=device)
    state = {k: v.to(device)[sel].cpu() for k, v in keep.items()}
    return rows, dict(cells=cells, arch=arch, size=size, L=L, ch=ch, state=state)


def _claim(path: Path, hours: float) -> bool:
    """True if this process now owns the stack. A lock older than `hours` belongs to a job that died."""
    if path.exists() and time.time() - path.stat().st_mtime > hours * 3600:
        path.unlink(missing_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{os.environ.get('SLURM_JOB_ID', 'local')} {os.getpid()}\n".encode())
    os.close(fd)
    return True


def part_train(cfg, out, workers):
    """`workers` processes share the device; each claims one stack after another."""
    if workers <= 1:
        return _train_loop(cfg, out)
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_train_loop, args=(cfg, str(out))) for _ in range(workers)]
    for p in procs:
        p.start()
        time.sleep(2.0)

    def stop(*_):
        for p in procs:
            p.terminate()                                                   # each worker releases its lock and exits
    signal.signal(signal.SIGTERM, stop)
    for p in procs:
        p.join()
    if any(p.exitcode for p in procs):
        raise SystemExit(f"train: worker exit codes {[p.exitcode for p in procs]}")


def _train_loop(cfg, out):
    import tempfile
    cache = f"inductor_{os.environ.get('SLURM_JOB_ID', 'local')}_{os.getpid()}"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(Path(tempfile.gettempdir()) / cache)                # one compile cache per worker
    import torch
    from markov_score import nn_torch as nt
    device = nt.pick_device(cfg["device"])
    rows_dir, weights, locks = (ensure_dir(Path(out) / d) for d in ("stacks", "weights", "locks"))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("SIGTERM: the job is out of time"))      # so that the lock is released
    todo = stacks_of(cfg)
    t_end = float(os.environ.get("MSD_STOP_AT", "inf"))                      # epoch seconds: do not start a stack after this
    print(f"  train: {len(todo)} stacks, {sum(len(s[3]) for s in todo) * len(cfg['lrs'])} networks on {device}", flush=True)
    failed = []
    for name, arch, size, cells in todo:
        if (rows_dir / f"{name}.csv").exists():
            continue
        if time.time() > t_end:
            print("  train: out of time, leaving the rest to the next job", flush=True)
            break
        lock = locks / f"{name}.lock"
        if not _claim(lock, float(cfg["lock_hours"])):
            continue
        try:
            rows, pack = run_stack(cfg, out, name, arch, size, cells, device)
            torch.save(pack, weights / f"{name}.pt.tmp")
            os.replace(weights / f"{name}.pt.tmp", weights / f"{name}.pt")
            write_csv(rows_dir / f"{name}.csv.tmp", rows)
            os.replace(rows_dir / f"{name}.csv.tmp", rows_dir / f"{name}.csv")
            (Path(out) / "snapshots" / f"{name}.pt").unlink(missing_ok=True)
        except Exception:                                           # report it, leave the stack for a later job, go on with the next
            import traceback
            print(f"  [E147] FAILED {name}\n{traceback.format_exc()}", flush=True)
            failed.append(name)
            continue
        finally:
            lock.unlink(missing_ok=True)
        cap = np.mean([r["at_cap"] for r in rows if r["chosen_lr"]])
        print(f"  [E147] {name}: {len(rows)} networks, {rows[0]['stack_wall'] / 60:.1f} min, on the last checkpoint {cap:.2f}",
              flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if failed:
        raise SystemExit(f"train: {len(failed)} stacks failed: {failed}")


# ============================================================================================ gate G2

def _rescore_cell(args):
    import torch
    from markov_score import nn_torch as nt
    from markov_score import stacked_nets as sn
    out, f = args
    torch.set_num_threads(1)
    pack = torch.load(f, map_location="cpu", weights_only=False)
    rows = []
    for m, cell in enumerate(pack["cells"]):
        model = sn.member(pack["state"], m, build(pack["arch"], pack["size"], pack["L"], pack["ch"], 0))
        den = nt.Denoiser(model, "eps")
        z = np.load(Path(out) / "bundles" / f"{eval_name(tuple(cell))}.npz")
        loss = []
        for i, t in enumerate(T_SCHEDULE):
            al, de = alpha_delta(t)
            X, Z = z["Xt"][i].astype(np.float64), z["Zt"][i].astype(np.float64)
            m_hat = np.concatenate([den.posterior_mean(X[a: a + 1024], t) for a in range(0, len(X), 1024)])
            loss.append(float((((X - al * m_hat) / np.sqrt(de) - Z) ** 2).mean()))
        rows.append(dict(stack=Path(f).stem, family=cell[0], key=cell[1], seed=cell[2], n=cell[3], arm=pack["arch"],
                         size=pack["size"], test=float(np.mean(loss))))
    return rows


def part_merge(cfg, out):
    """Every stack's rows in one file, once all stacks are there."""
    import pandas as pd
    names = [s[0] for s in stacks_of(cfg)]
    missing = [n for n in names if not (Path(out) / "stacks" / f"{n}.csv").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(names)} stacks missing, first {missing[:3]}")
    d = pd.concat([pd.read_csv(Path(out) / "stacks" / f"{n}.csv") for n in names], ignore_index=True)
    d.to_csv(Path(out) / "nets.csv", index=False)
    print(f"  merge: {len(names)} stacks, {len(d)} networks", flush=True)


def part_rescore(cfg, out, workers):
    cells = [(str(out), str(f)) for f in sorted((Path(out) / "weights").glob("*.pt"))]
    write_csv(Path(out) / "rescore.csv", run_cells(cells, _rescore_cell, workers, out, "rescore.csv", key=lambda a: Path(a[1]).stem))


def main() -> None:
    parser = experiment_parser("e147_paper_nets", "Every network of the paper with averaged weights, sizes and learning rates chosen")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"prep": ("data on the CPU", lambda o: part_prep(cfg, o, w)),
             "train": ("the networks, in stacks", lambda o: part_train(cfg, o, w)),
             "merge": ("all stacks in one file", lambda o: part_merge(cfg, o)),
             "rescore": ("the saved weights on the CPU (gate G2)", lambda o: part_rescore(cfg, o, w))}
    if args.list_parts:
        print("\n".join(parts))
        return
    selected = select_parts(parts, args.only)
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected) if args.only else "all"
    job = os.environ.get("SLURM_JOB_ID", "")
    resolved = {"quick": args.quick, "parts": list(selected), "overrides": args.set, "t_schedule": list(T_SCHEDULE),
                "architectures": SIZES, "family_cells": FAMILIES, "arms": ARCHS, **cfg}
    write_json(out / f"params_{tag}{'_' + job if job else ''}.json",
               json.loads(json.dumps({**resolved, **provenance(resolved)}, default=str)))
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(out)


if __name__ == "__main__":
    main()
