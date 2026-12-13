#!/usr/bin/env python
"""E118 — Table 1 at d = 128: every model trained at 32 and scored at 128, and every model trained at 128.

Table 1's columns in each source's own protocol (experiments imported, not copied):
    synthetic  laplace, field (E93): the MLP, window CNN and transformer retrained by E93's arm_net at d = 32 (gate G1),
               scored at 32 and on E93's d = 128 test bundle; the kernel and everything trained at 128 are frozen rows
               (E110, E93) read by the reader
    hairpin    E98's networks at 32 (E98's recipe, construction seeded), the frozen energy kernel (E109_inputs), both
               scored at 32 and on E109's d = 128 test bundle; the energy kernel and the networks trained at 128
    calcium    the same with E88/E96's recipe, on all 10 Spikefinder datasets

At 128 a network trained at 32 is scored directly (window CNN), window by window (MLP, transformer; markov_score.sliding,
windows of 32 every 16 sites, each site from the nearest centre) and as is (transformer). One row per (cell, arm,
train_d, test_d, mode), the test DSM averaged over the twelve levels.

PREDECLARED in experiments/registry/E118.json (G1-G3, P1-P5, D1-D3) before this file was written.

    python experiments/e118_table1_d128.py --quick --only synth,hairpin,calcium --output-dir outputs/E118_quick --workers 3
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e88_spikefinder as e88  # noqa: E402
import e93_alpha_scaling as e93  # noqa: E402
import e96_spikefinder_arms as e96  # noqa: E402
import e98_hairpin as e98  # noqa: E402
import e109_generation_paper as e109  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score import sliding as sl  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402
from markov_score.em import fit_em  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

T_SCHEDULE = e93.T_SCHEDULE
NETS = ("transformer", "mlp", "window")
HAIRPIN_DIR = os.environ.get("MSD_HAIRPIN_DIR", str(Path.home() / "msd-icml" / "data" / "pymbar-hairpin-20R55_4T"))
SPIKEFINDER_DIR = os.environ.get("MSD_SPIKEFINDER_DIR",
                                 str(Path.home() / "msd-icml" / "data" / "spikefinder" / "train" / "spikefinder.train"))
SETTINGS = dict(
    sizes={"laplace": (32, 2048), "field": (32, 2048), "hairpin": (16, 256), "calcium": (16, 512)},
    seeds={"laplace": tuple(range(8)), "field": tuple(range(8)), "hairpin": tuple(range(8)), "calcium": tuple(range(4))},
    synth=("laplace", "field"), calcium_sets=tuple(range(1, 11)), d_short=32, d_long=128, nets=NETS,
    # E93's run settings (outputs/hpc_E93_*_d32/params_run.json)
    e93=dict(e109.SETTINGS["e93"], net_checkpoints=(500, 1000, 2000, 4000, 8000, 16000, 32000)),
    hairpin=dict(e98.SETTINGS, data_dir=HAIRPIN_DIR), calcium=dict(e96.SETTINGS, data_dir=SPIKEFINDER_DIR),
    hairpin_reps_long=8, calcium_cap_long=512,                    # E109's long test bundles
)
QUICK = dict(
    sizes={"laplace": (32,), "field": (32,), "hairpin": (16,), "calcium": (16,)},
    seeds={d: (0,) for d in ("laplace", "field", "hairpin", "calcium")}, synth=("laplace",), calcium_sets=(7,),
    e93=dict(e109.QUICK["e93"], net_checkpoints=(10, 20)),
    hairpin=dict(e98.SETTINGS, data_dir=HAIRPIN_DIR, **e98.QUICK),
    calcium=dict(e96.SETTINGS, data_dir=SPIKEFINDER_DIR, **{k: v for k, v in e96.QUICK.items() if k != "datasets"}),
)


# ============================================================================================ shared

def _den(model):
    from markov_score import nn_torch as nt
    return nt.Denoiser(model, "eps").posterior_mean


def modes_at_long(arch, model, d_short):
    """How a network trained on windows of d_short is scored on longer windows."""
    pm = _den(model)
    if arch == "window":
        return {"direct": pm}
    out = {"slide": sl.slide_pm(pm, d_short, "centre")}
    if arch == "transformer":
        out["plain"] = pm
    return out


def net_dsm(pm, W, xi) -> float:
    return float(np.mean(list(e98._dsm_net(_Pm(pm), W, xi).values())))


class _Pm:                                                         # e98._dsm_net wants an object with posterior_mean
    def __init__(self, pm):
        self.posterior_mean = pm


def train_source_net(arch, hp, lr, d, W, val, ladder, cfg, init_tag, train_seed):
    """E98's / E88's network recipe (12 levels, eps, the ladder, the lowest validation DSM), construction seeded."""
    import torch
    from markov_score import nn_torch as nt
    torch.set_num_threads(int(cfg.get("torch_threads", 1)))
    t0 = time.time()
    torch.manual_seed(int(init_tag.integers(0, 2**31 - 1)))
    model = nt.build(arch, d, **hp)
    ck = tuple(int(c) for c in ladder)
    tcfg = nt.TrainConfig(steps=max(ck), batch_size=int(cfg["batch_size"]), lr=lr, grad_clip=cfg["grad_clip"],
                          parameterization="eps", loss="dsm", checkpoints=ck, t_levels=T_SCHEDULE, device="cpu",
                          seed=int(train_seed.integers(0, 2**31 - 1)))
    saved = nt.train(model, W, tcfg)
    curve, best, best_v = {}, None, np.inf
    for step in sorted(saved):
        v = net_dsm(_den(nt.load_checkpoint(model, saved[step])), *val)
        curve[step] = v
        if v < best_v:
            best, best_v = step, v
    nt.load_checkpoint(model, saved[best])
    model.eval()
    return model, dict(checkpoint=best, at_cap=int(best == max(saved)), val=best_v, train_wall=time.time() - t0,
                       n_params=int(nt.n_params(model)), n_train=len(W),
                       val_curve=";".join(f"{a}:{b:.6f}" for a, b in sorted(curve.items())))


def fit_energy(init, grid, w, W, S, val, ladder):
    """The sources' energy-kernel fit: EM on the measured windows, the ladder, the lowest validation DSM."""
    t0 = time.time()
    ck = tuple(int(c) for c in ladder)
    _, trace, saved = fit_em(init, grid, w, e88.em_groups(W, S), n_iters=max(ck), tol=1e-12, checkpoints=set(ck))
    Wv, Sv, xi_v = val
    curve, best, best_v = {}, None, np.inf
    for it in sorted(saved):
        try:
            v = float(np.mean(list(e88.kernel_dsm(saved[it].log_transition_matrix(grid), grid, w, Wv, Sv, xi_v).values())))
        except FloatingPointError:
            v = np.inf
        curve[it] = v
        if v < best_v:
            best, best_v = it, v
    if best is None:
        raise FloatingPointError("every checkpoint lost mass on the validation windows")
    return saved[best].log_transition_matrix(grid), dict(
        checkpoint=best, at_cap=int(best == max(saved)), val=best_v, train_wall=time.time() - t0, n_train=len(W),
        n_params=int(len(np.asarray(saved[best].theta))), val_curve=";".join(f"{a}:{b:.6f}" for a, b in sorted(curve.items())))


def frozen_energy(ds, k, seed, n):
    from markov_score.energy_kernel import NeuralEnergyKernel
    r = e109.frozen_kernel(ds, k, seed, n)
    grid, w = make_grid(float(r["half_width"]), int(r["grid_size"]))
    kern = NeuralEnergyKernel.from_theta([float(x) for x in r["theta"].split(";")], int(r["hidden"]), float(r["half_width"]))
    return kern.log_transition_matrix(grid), grid, w


def kernel_dsm(lk, grid, w, W, S, xi) -> float:
    return float(np.mean(list(e88.kernel_dsm(lk, grid, w, W, S, xi).values())))


def _noise(rng, shape):
    return {t: rng.standard_normal(shape) for t in T_SCHEDULE}


# ============================================================================================ synthetic (E93)

def e93_net(cfg, data, base, arch):
    """e93.arm_net exactly, returning the selected network as well as its row."""
    import torch
    from markov_score import nn_torch as nt
    torch.set_num_threads(int(cfg["torch_threads"]))
    t0 = time.time()
    conf = e93.NETS[arch]
    ck = tuple(int(c) for c in cfg["net_checkpoints"])
    torch.manual_seed(int(rng_for("e93-net-init", arch, data["tag"], base["seed"], base["n"]).integers(0, 2**31 - 1)))
    model = nt.build(arch, base["d"], **conf["hp"])
    tcfg = nt.TrainConfig(steps=max(ck), batch_size=cfg["batch_size"], lr=conf["lr"], grad_clip=cfg["grad_clip"],
                          parameterization="eps", loss="dsm", checkpoints=ck, t_levels=T_SCHEDULE,
                          seed=int(rng_for("e93-net-train", arch, data["tag"], base["seed"], base["n"]).integers(0, 2**31 - 1)),
                          hutchinson=(arch != "window"))
    saved = nt.train(model, data["A"], tcfg)
    cand = {step: (lambda st=step: nt.Denoiser(nt.load_checkpoint(model, saved[st]), "eps").posterior_mean)
            for step in sorted(saved)}
    row = e93._pick(cand, data, base, arch, t0, n_params=int(nt.n_params(model)))
    nt.load_checkpoint(model, saved[row["checkpoint"]])
    model.eval()
    return model, row


def cell_synth(cfg, ds, seed, n):
    c93 = dict(cfg["e93"])
    d0, d1 = int(cfg["d_short"]), int(cfg["d_long"])
    data = e93.make_data(c93, ds, d0, seed, n)
    long_test = e93.make_data(c93, ds, d1, seed, n)["test"]
    base = dict(dataset=ds, k=0, seed=seed, n=n)
    rows = []
    for arch in cfg["nets"]:
        model, row = e93_net(c93, data, dict(dataset=ds, d=d0, seed=seed, n=n), arch)
        info = dict(checkpoint=row["checkpoint"], at_cap=row["at_cap"], n_params=row["n_params"], n_train=n,
                    val=row["val_excess"], train_wall=row["wall"])
        rows.append({**base, "arm": arch, "train_d": d0, "test_d": d0, "mode": "direct", "dsm": row["dsm"],
                     "excess": row["excess"], "bayes": row["bayes"], **info})
        for mode, pm in modes_at_long(arch, model, d0).items():
            ex, bay = e93.excess_levels(pm, long_test)
            rows.append({**base, "arm": arch, "train_d": d0, "test_d": d1, "mode": mode, "dsm": float(ex.mean() + bay.mean()),
                         "excess": float(ex.mean()), "bayes": float(bay.mean()), **info})
    return rows


# ============================================================================================ hairpin (E98)

def hairpin_data(cfg, seed, n):
    c98 = dict(cfg["hairpin"])
    data = e98.load(c98)
    d1 = int(cfg["d_long"])

    def blocks(z, d):
        return z[: (len(z) // d) * d].reshape(-1, d)
    Wt = np.tile(blocks(data["test"], d1), (int(cfg["hairpin_reps_long"]), 1))            # E109's long test bundle
    Wv = np.tile(blocks(data["val"], d1), (int(c98["n_rep_val"]), 1))
    z, st = data["train"], int(c98["stride"])
    P = np.stack([z[i: i + d1] for i in range(0, len(z) - d1 + 1, st)])                  # E98's pool, windows of 128
    W1 = P[rng_for("e118-hairpin-train", seed, n).permutation(len(P))[: int(n)]]
    sig = lambda W: np.full(len(W), data["sigma"])  # noqa: E731
    return dict(c98=c98, data=data, W0=e98.train_set(c98, data, seed, n), val0=e98.scored(c98, data, "val", seed),
                test0=e98.scored(c98, data, "test", seed), W1=W1, sig=sig,
                val1=(Wv, _noise(rng_for("e118-hairpin-val", seed, d1), Wv.shape)),
                test1=(Wt, _noise(rng_for("e109-hairpin-test", seed, d1), Wt.shape)))


def cell_hairpin(cfg, group, seed, n):
    H = hairpin_data(cfg, seed, n)
    c98, sig = H["c98"], H["sig"]
    d0, d1 = int(cfg["d_short"]), int(cfg["d_long"])
    base = dict(dataset="hairpin", k=0, seed=seed, n=n)
    rows = []
    if group == "kern":
        lk, grid, w = frozen_energy("hairpin", 0, seed, n)
        for d, (W, xi) in ((d0, H["test0"]), (d1, H["test1"])):
            rows.append({**base, "arm": "kernel", "train_d": d0, "test_d": d, "mode": "direct",
                         "dsm": kernel_dsm(lk, grid, w, W, sig(W), xi), "note": "frozen E98 energy"})
        grid, w = make_grid(c98["half_width"], int(c98["grid_size"]))
        Wv, xv = H["val1"]
        lk1, info = fit_energy(e98._kernel0(c98, "energy", seed, n), grid, w, H["W1"], sig(H["W1"]), (Wv, sig(Wv), xv),
                               c98["energy_ladder"])
        Wt, xt = H["test1"]
        rows.append({**base, "arm": "kernel", "train_d": d1, "test_d": d1, "mode": "direct",
                     "dsm": kernel_dsm(lk1, grid, w, Wt, sig(Wt), xt), **info})
        return rows
    for arch in cfg["nets"]:
        hp, lr = e98.NET_HP[arch]
        if group == "nets32":
            model, info = train_source_net(arch, hp, lr, d0, H["W0"], H["val0"], c98["net_ladder"], c98,
                                           rng_for("e118-net-init", "hairpin", 0, seed, n, arch, d0),
                                           rng_for("e98-net-seed", seed, n, arch))
            rows.append({**base, "arm": arch, "train_d": d0, "test_d": d0, "mode": "direct",
                         "dsm": net_dsm(_den(model), *H["test0"]), **info})
            for mode, pm in modes_at_long(arch, model, d0).items():
                rows.append({**base, "arm": arch, "train_d": d0, "test_d": d1, "mode": mode, "dsm": net_dsm(pm, *H["test1"]),
                             **info})
        else:
            model, info = train_source_net(arch, hp, lr, d1, H["W1"], H["val1"], c98["net_ladder"], c98,
                                           rng_for("e118-net-init", "hairpin", 0, seed, n, arch, d1),
                                           rng_for("e118-net-seed", "hairpin", 0, seed, n, arch, d1))
            rows.append({**base, "arm": arch, "train_d": d1, "test_d": d1, "mode": "direct",
                         "dsm": net_dsm(_den(model), *H["test1"]), **info})
    return rows


# ============================================================================================ calcium (E88 / E96)

_NEURONS: dict = {}


def calcium_data(cfg, k, seed, n):
    c96 = dict(cfg["calcium"])
    if k not in _NEURONS:
        _NEURONS.clear()
        _NEURONS[k] = e88.load_dataset(c96, k)
    neurons = _NEURONS[k]
    sp = e88.split(c96, k, seed, neurons)                         # E88's split at 32 (the neuron split is shared)
    d1 = int(cfg["d_long"])
    clip = e88.clip_level(c96)

    def pool(ids):
        W = [np.clip(e88.windows(neurons[i]["F"], d1), -clip, clip) for i in ids]
        S = [np.full(len(x), neurons[i]["sigma"]) for i, x in zip(ids, W)]
        return np.concatenate(W), np.concatenate(S)
    Wtr, Str = pool(sp["train_ids"])
    pv = rng_for("e118-calcium-val", k, seed).permutation(len(Wtr))
    n_val = min(int(c96["n_val"]), len(Wtr) // 4)
    val, rest = pv[:n_val], pv[n_val:]
    take = rest[rng_for("e118-calcium-train", k, seed, n).permutation(len(rest))[: int(n)]]
    Wte, Ste = pool(sp["test_ids"])                               # E109's long test bundle
    keep = rng_for("e109-calcium-test", k, seed, d1).permutation(len(Wte))[: int(cfg["calcium_cap_long"])]
    Wte, Ste = Wte[keep], Ste[keep]
    W0, S0 = e88.train_set(c96, k, seed, n, sp)
    Wv0, Sv0 = sp["val"]
    Wt0, St0 = sp["test"]
    return dict(c96=c96, W0=W0, S0=S0, val0=(Wv0, Sv0, e88.noises("e88-val-noise", k, seed, Wv0.shape)),
                test0=(Wt0, St0, e88.noises("e88-test-noise", k, seed, Wt0.shape)), W1=Wtr[take], S1=Str[take],
                val1=(Wtr[val], Str[val], _noise(rng_for("e118-calcium-val-noise", k, seed, d1), Wtr[val].shape)),
                test1=(Wte, Ste, _noise(rng_for("e109-calcium-noise", k, seed, d1), Wte.shape)))


def cell_calcium(cfg, group, k, seed, n):
    C = calcium_data(cfg, k, seed, n)
    c96 = C["c96"]
    d0, d1 = int(cfg["d_short"]), int(cfg["d_long"])
    base = dict(dataset="calcium", k=k, seed=seed, n=n)
    rows = []
    if group == "kern":
        lk, grid, w = frozen_energy("calcium", k, seed, n)
        for d, (W, S, xi) in ((d0, C["test0"]), (d1, C["test1"])):
            rows.append({**base, "arm": "kernel", "train_d": d0, "test_d": d, "mode": "direct",
                         "dsm": kernel_dsm(lk, grid, w, W, S, xi), "note": "frozen E96 energy"})
        grid, w = make_grid(c96["half_width"], int(c96["grid_size"]))
        lk1, info = fit_energy(e88._kernel0(c96, "energy", k, seed, n), grid, w, C["W1"], C["S1"], C["val1"],
                               e88._ladder(c96, "energy"))
        W, S, xi = C["test1"]
        rows.append({**base, "arm": "kernel", "train_d": d1, "test_d": d1, "mode": "direct",
                     "dsm": kernel_dsm(lk1, grid, w, W, S, xi), **info})
        return rows
    for arch in cfg["nets"]:
        hp, lr = e88.NET_HP[arch]
        if group == "nets32":
            model, info = train_source_net(arch, hp, lr, d0, C["W0"], C["val0"][::2], c96["net_ladder"], c96,
                                           rng_for("e118-net-init", "calcium", k, seed, n, arch, d0),
                                           rng_for("e88-net-seed", k, seed, n, arch))
            rows.append({**base, "arm": arch, "train_d": d0, "test_d": d0, "mode": "direct",
                         "dsm": net_dsm(_den(model), *C["test0"][::2]), **info})
            for mode, pm in modes_at_long(arch, model, d0).items():
                rows.append({**base, "arm": arch, "train_d": d0, "test_d": d1, "mode": mode,
                             "dsm": net_dsm(pm, *C["test1"][::2]), **info})
        else:
            model, info = train_source_net(arch, hp, lr, d1, C["W1"], C["val1"][::2], c96["net_ladder"], c96,
                                           rng_for("e118-net-init", "calcium", k, seed, n, arch, d1),
                                           rng_for("e118-net-seed", "calcium", k, seed, n, arch, d1))
            rows.append({**base, "arm": arch, "train_d": d1, "test_d": d1, "mode": "direct",
                         "dsm": net_dsm(_den(model), *C["test1"][::2]), **info})
    return rows


# ============================================================================================ driver

def _cell(args):
    cfg, family, ds, k, seed, n, group = args
    t0 = time.time()
    try:
        if family == "synth":
            rows = cell_synth(cfg, ds, seed, n)
        elif family == "hairpin":
            rows = cell_hairpin(cfg, group, seed, n)
        else:
            rows = cell_calcium(cfg, group, k, seed, n)
        for r in rows:
            r.setdefault("failed", 0)
    except FloatingPointError as e:                                # the sources' rule: a failed cell is a row
        rows = [dict(dataset=ds, k=k, seed=seed, n=n, arm="kernel" if group == "kern" else group, failed=1, error=str(e))]
    for r in rows:
        r.update(group=group, cell_wall=time.time() - t0)
    print(f"  [E118] {ds}{k or ''} s={seed} n={n} {group} done in {time.time() - t0:.0f} s: " + " ".join(
        f"{r['arm']}{r.get('train_d', '')}->{r.get('test_d', '')}{'/' + r['mode'] if r.get('mode') not in (None, 'direct') else ''}"
        f"={r.get('dsm', np.nan):.4f}" for r in rows), flush=True)
    return rows


def _cells(cfg, family):
    if family == "synth":
        return [(cfg, "synth", ds, 0, s, n, "nets32") for ds in cfg["synth"] for n in sorted(cfg["sizes"][ds], reverse=True)
                for s in cfg["seeds"][ds]]
    ks = tuple(cfg["calcium_sets"]) if family == "calcium" else (0,)
    return [(cfg, family, family, int(k), s, n, g) for g in ("kern", "nets128", "nets32")       # the slow groups first
            for n in sorted(cfg["sizes"][family], reverse=True) for k in ks for s in cfg["seeds"][family]]


def part(cfg, out, workers, family):
    rows = run_cells(_cells(cfg, family), _cell, workers, out, f"{family}.csv",
                     key=lambda c: f"{c[2]}_k{c[3]}_s{c[4]}_n{c[5]}_{c[6]}")
    write_csv(Path(out) / f"{family}.csv", rows)


def main() -> None:
    parser = experiment_parser("e118_table1_d128", "Table 1 at d = 128: trained at 32 and scored at 128, trained at 128")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {f: (f"the {f} columns", lambda c, o, f=f: part(c, o, w, f)) for f in ("synth", "hairpin", "calcium")}
    if args.list_parts:
        print("\n".join(parts))
        return
    selected = select_parts(parts, args.only)
    out = ensure_dir(args.output_dir)
    tag = "_".join(selected) if args.only else "all"
    resolved = {"quick": args.quick, "parts": list(selected), "overrides": args.set, **cfg}
    write_json(out / f"params_{tag}.json", {**resolved, **provenance(resolved)})
    for name, (label, fn) in selected.items():
        print(f"[{name}] {label} ...", flush=True)
        fn(cfg, out)


if __name__ == "__main__":
    main()
