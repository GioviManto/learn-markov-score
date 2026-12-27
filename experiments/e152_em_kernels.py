#!/usr/bin/env python
"""E152 — the paper's kernels learned by EM, with the stall of Adam repaired and iteration caps that do not bind.

Data, starts, noise, validation and test sets are the source experiments' own functions (E93, E94, E03/E56/E113/E115, E95,
E98, E96); EM's loop is `em.fit_em`, untouched. Three things change: the neural kernel restarts Adam after a rejected
step everywhere, the ladders are longer (each contains the old one), and the E-step, the BP of the scoring and the gradient
M-steps run on a GPU (`markov_score.em_torch`, tested against the CPU code). The part `check` repeats old cells with the
old settings.

PREDECLARED in experiments/registry/E152.json before this file was written.

    PYTHONPATH=src python experiments/e152_em_kernels.py --quick --output-dir outputs/E152_quick --workers 2
"""
from __future__ import annotations

import multiprocessing
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from frozen_config import FROZEN  # noqa: E402
from markov_score import em_torch  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402
from markov_score.em import fit_em  # noqa: E402
from markov_score.kernels import MDNKernel, MixtureInnovationKernel  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.priors import LaplaceAR1  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

import e03_baselines as e03  # noqa: E402
import e14_regime_baselines as e14  # noqa: E402
import e33_field_learning as e33  # noqa: E402
import e55_unet_energy as e55  # noqa: E402
import e56_kernel_families as e56  # noqa: E402
import e58_clean_kernel as e58  # noqa: E402
import e88_spikefinder as e88  # noqa: E402
import e93_alpha_scaling as e93  # noqa: E402
import e94_dsm_curves as e94  # noqa: E402
import e95_field_table as e95  # noqa: E402
import e96_spikefinder_arms as e96  # noqa: E402
import e98_hairpin as e98  # noqa: E402
import e130_reruns as e130  # noqa: E402

MORE = (1600, 2400, 3200, 4800, 6400)
L93 = e93._ladder(800)
SETTINGS = dict(
    device="cuda", torch_threads=1, components=(1, 2, 4, 8, 16), mdn_hidden=32,
    cells93=dict(half_width=FROZEN.half_width, grid_size=FROZEN.n_grid, n_val=256, n_test=512,
                 energy_lr=e58.SETTINGS["energy_lr"], energy_inner=e58.SETTINGS["energy_inner"]),
    main_sizes={32: (32, 128, 512, 2048, 8192, 32768), 128: (32, 128, 512, 2048, 8192)}, main_seeds=tuple(range(8)),
    curve_seeds=tuple(range(16)), curve_n=2048, shape_seeds=tuple(range(16)), shape_sizes=(32, 128, 512, 2048),
    temps_seeds=tuple(range(8)), temps_n=2048, hairpin_seeds=tuple(range(8)), hairpin_sizes=(16, 32, 64, 128, 256),
    hairpin_mdn_sizes=(16, 64, 256), calcium_seeds=(0, 1, 2, 3), calcium_sets=tuple(range(1, 11)),
    calcium_sizes=(16, 32, 64, 128, 256, 512), calcium_mdn=(7, (16, 128, 512)),
    ladders=dict(main=L93 + (1600, 3200, 6400), curves=e94.EM_LADDER + (1600, 2400, 3200), shapes=e56.LADDER + (3200, 4800, 6400),
                 temps=L93 + (1600, 3200, 6400), recordings=e56.LADDER + (3200, 4800, 6400, 9600),
                 own=e56.LADDER + (3200, 4800, 6400, 9600, 12800)),
)
QUICK = dict(
    device="cpu", components=(1, 2), cells93=dict(SETTINGS["cells93"], grid_size=101, n_val=16, n_test=16),
    main_sizes={8: (16,)}, main_seeds=(0,), curve_seeds=(0,), curve_n=16, shape_seeds=(0,), shape_sizes=(32,), temps_seeds=(0,),
    temps_n=16, hairpin_seeds=(0,), hairpin_sizes=(16,), hairpin_mdn_sizes=(16,), calcium_seeds=(0,), calcium_sets=(7,),
    calcium_sizes=(16,), calcium_mdn=(7, (16,)),
    ladders={k: (2, 4) for k in ("main", "curves", "shapes", "temps", "recordings", "own")},
)


# --------------------------------------------------------------------------------------------- one fit, all parts

def _device(cfg) -> str:
    """The workers of the pool share the job's GPUs in turn."""
    if cfg["device"] != "cuda":
        return cfg["device"]
    ident = multiprocessing.current_process()._identity
    return f"cuda:{(ident[0] - 1 if ident else 0) % torch.cuda.device_count()}"


def _bp(dev):
    """`grid_bp_batch` for scoring functions that read only the means."""
    return lambda grid, w, lk, X, al, de, log_mu=None, **k: (em_torch.posterior_mean(grid, w, lk, X, al, de, log_mu, dev), None)


class Bundle(dict):
    """A noisy bundle {t: (X, exact posterior mean)} that remembers its clean sequences."""
    clean = None


@contextmanager
def clean_kept():
    """The sources draw a bundle's clean sequences and drop them; inside this, they stay on the bundle (same draws)."""
    old = {m: m._bundle for m in (e03, e55)}

    def keep(f):
        def g(*a, **k):
            A, out = f(*a, **k)
            b = Bundle(out)
            b.clean = A
            return A, b
        return g
    for m, f in old.items():
        m._bundle = keep(f)
    try:
        yield
    finally:
        for m, f in old.items():
            m._bundle = f


def fit(kernel, grid, w, groups, ladder, *, dev, tol, log_mu, val, every=None):
    """EM at a ladder of iterations; `val(kernel)` scores each, the lowest is kept (ties: the earlier), as in the sources.
    On synthetic data `val` returns two numbers: the loss against the exact score, which chooses, as in the sources and for
    the networks, and the DSM loss against the noise itself, the only one a user has; its choice is kept as row["_other"]."""
    t0 = time.time()
    em_torch.use(dev)
    try:
        _, trace, saved = fit_em(kernel, grid, w, groups, n_iters=max(ladder), tol=tol, checkpoints=set(ladder), log_mu=log_mu)
    finally:
        em_torch.use(None)
    ev = np.array(trace.log_evidence)
    return choose(saved, ladder, val, every, t0, n_iters=len(ev), stop=trace.stop_reason,
                  drop=float(max(0.0, -np.min(np.diff(ev)))) if len(ev) > 1 else 0.0)


def choose(saved, ladder, val, every, t0, **info):
    """The kernel kept among the saved ones, and its row."""
    curve, plain = {}, {}
    for it in sorted(saved):
        try:
            v = np.atleast_1d(val(saved[it]))
        except FloatingPointError:
            v = np.array([np.inf])
        curve[it], plain[it] = float(v[0]), float(v[-1])
    best = min(curve, key=curve.get)
    if not np.isfinite(curve[best]):
        raise FloatingPointError("no checkpoint could be scored")
    k = saved[best]
    row = dict(checkpoint=best, last=max(saved), at_cap=int(best == max(saved)), top=max(ladder), **info, final_lr=float(getattr(saved[max(saved)], "lr", np.nan)), val=curve[best],
               val_curve=";".join(f"{a}:{b:.8g}" for a, b in curve.items()), wall_fit=time.time() - t0,
               theta=";".join(f"{x:.12g}" for x in np.asarray(k.theta, float).ravel()), n_params=int(np.asarray(k.theta).size))
    other = min(plain, key=plain.get)
    row.update(checkpoint_dsm=other, val_dsm_curve=";".join(f"{a}:{b:.8g}" for a, b in plain.items()), _other=saved[other])
    if every is not None:
        row["test_curve"] = ";".join(f"{it}:{np.atleast_1d(every(saved[it]))[0]:.8g}" for it in sorted(saved))
    return k, row


def mdn(start, version, dev):
    return em_torch.MDNOwn.start(start, dev) if version == "own" else em_torch.MDNShared.start(start, device=dev)


def _mixture(C, rho, var, rng, dev):
    return em_torch.MixtureTorch.start(MixtureInnovationKernel.init(C, rho=rho, var=var, rng=rng), dev)


def _mean(data, k, dev):
    mu = data["mu_fn"](k) if data["mu_fn"] is not None else None
    lk = k.log_transition_matrix(data["grid"])
    return lambda X, t: em_torch.posterior_mean(data["grid"], data["w"], lk, X, *alpha_delta(t), log_mu=mu, device=dev)


def _synthetic(data, bundle, dev):
    """The excess DSM loss against the exact score; on a bundle with its clean sequences, also the DSM loss itself:
    (alpha^2 / Delta) mean (m_hat - a)^2 per level."""
    def score(k):
        m, exact, plain = _mean(data, k, dev), [], []
        for t in e93.T_SCHEDULE:
            (X, ref), (al, de) = bundle[t], alpha_delta(t)
            hat = m(X, t)
            exact.append(al ** 2 / de * float(((hat - ref) ** 2).sum()) / X.size)
            if getattr(bundle, "clean", None) is not None:
                plain.append(al ** 2 / de * float(((hat - bundle.clean) ** 2).mean()))
        return (float(np.mean(exact)), float(np.mean(plain))) if plain else float(np.mean(exact))
    return score


def _finish(data, k, row, dev):
    """The row with the test loss of the chosen kernel, and of the one that the DSM loss on validation would have chosen."""
    ex, bay = e93.excess_levels(_mean(data, k, dev), data["test"])
    other = e93.excess_levels(_mean(data, row["_other"], dev), data["test"])[0] if row["checkpoint_dsm"] != row["checkpoint"] else ex
    return {**{a: b for a, b in row.items() if a != "_other"}, "excess": float(ex.mean()), "bayes": float(bay.mean()),
            "dsm": float(ex.mean() + bay.mean()), "levels": ";".join(f"{v:.8g}" for v in ex), "excess_dsm_choice": float(other.mean())}


# --------------------------------------------------------------------------------------------- the parts' cells

def _neural93(cfg, tag, seed, n, arm, dev, fresh=True):
    return replace(e93._energy_init(cfg["cells93"], tag, seed, n, arm), fresh_on_reject=fresh, device=dev)


def cell_main(cfg, dev, c):
    ds, d, n, seed = c["dataset"], c["d"], c["n"], c["seed"]
    with clean_kept():
        data = e93.make_data(cfg["cells93"], ds, d, seed, n)
    groups = [(X, *alpha_delta(t)) for X, t in e14._one_view_groups(data["A"], f"e93-em-{data['tag']}-M{n}", seed, d)]
    if c["arm"] == "neural":
        k0 = _neural93(cfg, data["tag"], seed, n, "em", dev, c.get("fresh", True))
    else:
        k0 = _mixture(8, e58.SETTINGS["em_init_rho"], e58.SETTINGS["em_init_var"], rng_for("e93-mix-init", data["tag"], seed, n), dev)
    k, row = fit(k0, data["grid"], data["w"], groups, c["ladder"], dev=dev, tol=FROZEN.em_loglik_tol, log_mu=data["em_mu"],
                 val=_synthetic(data, data["val"], dev))
    return _finish(data, k, row, dev)


def cell_clean(cfg, dev, c):
    """E130's fit on the clean sequences (the same M-step, repeated on the pairs of neighbours), on the EM fits' ladder."""
    ds, d, n, seed = c["dataset"], c["d"], c["n"], c["seed"]
    with clean_kept():
        data = e93.make_data(cfg["cells93"], ds, d, seed, n)
    t0, grid = time.time(), data["grid"]
    saved, info = e130.ladder_fit(_neural93(cfg, data["tag"], seed, n, "clean", dev), grid, e93.clean_statistics(grid, data["A"]), set(c["ladder"]))
    k, row = choose(saved, c["ladder"], _synthetic(data, data["val"], dev), None, t0, n_iters=max(saved), stop="ladder", n_reject=info["n_reject"])
    return _finish(data, k, row, dev)


def cell_curves(cfg, dev, c):
    n, seed = c["n"], c["seed"]
    c93 = dict(cfg["cells93"], n_val=min(64, cfg["cells93"]["n_val"]))
    with clean_kept():
        data = e93.make_data(c93, "laplace", c["d"], seed, n)
    groups = [(X, *alpha_delta(t)) for X, t in e14._one_view_groups(data["A"], f"e94-em-{data['tag']}", seed, c["d"])]
    if c["arm"] == "neural":
        k0 = _neural93(cfg, data["tag"], seed, n, "e94em", dev)
    else:
        k0 = _mixture(e58.SETTINGS["components"], e58.SETTINGS["em_init_rho"], e58.SETTINGS["em_init_var"],
                      rng_for("e94-mix-init", data["tag"], seed), dev)
    k, row = fit(k0, data["grid"], data["w"], groups, c["ladder"], dev=dev, tol=FROZEN.em_loglik_tol, log_mu=None,
                 val=_synthetic(data, data["val"], dev), every=_synthetic(data, data["test"], dev))
    return _finish(data, k, row, dev)


def cell_shapes(cfg, dev, c):
    n, seed = c["n"], c["seed"]
    q = cfg["cells93"]["grid_size"] != FROZEN.n_grid
    c56 = {**e56.SETTINGS, **(e56.QUICK if q else {})}
    grid, w = make_grid(c56["half_width"], c56["grid_size"])
    with clean_kept():
        A, val, test, _ = e03._cell_common(c56, seed, n)
    groups = [(X, *alpha_delta(t)) for X, t in e03._one_view_groups(A, seed)]
    if c["arm"] == "neural":
        s = int(rng_for("e56-energy-init", seed, n).integers(0, 2**31 - 1))
        k0 = e56.NeuralEnergyKernel.init(hidden=16, seed=s, half_width=c56["half_width"], lr=c56["energy_lr"],
                                         n_inner=c56["energy_inner"], device=dev, fresh_on_reject=True)
    elif c["arm"] == "mixture":
        k0 = _mixture(8, 0.3, 0.8, rng_for("e30-em-init", seed, n), dev)
    else:
        k0 = mdn(MDNKernel.init(c["C"], cfg["mdn_hidden"], rng_for("e30-mdn-init", seed, n)), c["version"], dev)
    data = dict(grid=grid, w=w, mu_fn=None, test=test)

    def risk(k, bundle):
        m = _mean(data, k, dev)
        return e03._risk([e03._sq(m(X, t), ref, X, t, e03.REGIONS["all"]) for t, (X, ref) in bundle.items()])
    k, row = fit(k0, grid, w, groups, c["ladder"], dev=dev, tol=FROZEN.em_loglik_tol, log_mu=None,
                 val=(lambda k: risk(k, val)) if c.get("rule") == "risk" else _synthetic(data, val, dev))      # E56's rule: check only
    lk = k.log_transition_matrix(grid)
    out = Path(cfg["_out"]) / "kernels"
    np.savez_compressed(ensure_dir(out) / f"{seed}_{n}_{c['name']}.npz", theta=np.asarray(k.theta), grid=grid,
                        log_k=e56._normalised(lk, w)[:, [int(np.argmin(np.abs(grid - a))) for a in (-1.0, 0.0, 1.0)]].T)
    return {**_finish(data, k, row, dev), "risk": risk(k, test),
            "hellinger": e56.kernel_hellinger(lk, LaplaceAR1(FROZEN.rho).log_transition_matrix(grid), grid, w)}


def cell_temps(cfg, dev, c):
    n, seed = c["n"], c["seed"]
    with clean_kept():
        data = e95.field_data(cfg["cells93"], c["dataset"], seed, n)
    groups = [(X, *alpha_delta(t)) for X, t in e14._one_view_groups(data["A"], f"e95-em-{data['tag']}-M{n}", seed, data["d"])]
    if c["arm"] == "neural":
        k0 = _neural93(cfg, data["tag"], seed, n, "e95", dev)
    else:
        k0 = mdn(MDNKernel.init(e33.SETTINGS["mdn_components"], e33.SETTINGS["mdn_hidden"],
                                rng_for("e95-init", "mdn", data["tag"], seed, n)), c["version"], dev)
    k, row = fit(k0, data["grid"], data["w"], groups, c["ladder"], dev=dev, tol=FROZEN.em_loglik_tol, log_mu=data["em_mu"],
                 val=_synthetic(data, data["val"], dev))
    return _finish(data, k, row, dev)


def _recording(dev, k0, grid, w, W, S, ladder, val, test):
    """E98's and E88's cells: DSM on the validation windows picks the checkpoint, DSM on the test windows is reported."""
    def dsm(k, part):
        return e88.kernel_dsm(k.log_transition_matrix(grid), grid, w, *part)
    e88.grid_bp_batch = _bp(dev)
    k, row = fit(k0, grid, w, e88.em_groups(W, S), ladder, dev=dev, tol=1e-12, log_mu=None,
                 val=lambda k: np.mean(list(dsm(k, val).values())))
    per = list(dsm(k, test).values())
    del row["_other"]                                                   # here the DSM loss itself is what chooses
    return {**row, "dsm": float(np.mean(per)), "levels": ";".join(f"{v:.8g}" for v in per), "n_train": len(W)}


def cell_hairpin(cfg, dev, c):
    n, seed = c["n"], c["seed"]
    q = cfg["cells93"]["grid_size"] != FROZEN.n_grid
    c98 = {**e98.SETTINGS, **(e98.QUICK if q else {}), "device": dev}
    data = e98.load(c98)
    W, (grid, w) = e98.train_set(c98, data, seed, n), make_grid(c98["half_width"], int(c98["grid_size"]))
    k0 = e98._kernel0(c98, "energy", seed, n) if c["arm"] == "neural" else \
        mdn(MDNKernel.init(c["C"], cfg["mdn_hidden"], rng_for("e115-mdn-init", "hairpin", c["C"], seed, n)), c["version"], dev)
    parts = {}
    for p in ("val", "test"):
        Wp, xi = e98.scored(c98, data, p, seed)
        parts[p] = (Wp, e98.sig(data, Wp), xi)
    return _recording(dev, k0, grid, w, W, e98.sig(data, W), c["ladder"], parts["val"], parts["test"])


def cell_calcium(cfg, dev, c):
    ds, n, seed = int(c["dataset"]), c["n"], c["seed"]
    q = cfg["cells93"]["grid_size"] != FROZEN.n_grid
    c96 = {**e96.SETTINGS, **(e96.QUICK if q else {}), "device": dev}
    sp = e88.split(c96, ds, seed, e88.load_dataset(c96, ds))
    W, S = e88.train_set(c96, ds, seed, n, sp)
    grid, w = make_grid(c96["half_width"], int(c96["grid_size"]))
    k0 = e88._kernel0(c96, "energy", ds, seed, n) if c["arm"] == "neural" else \
        mdn(MDNKernel.init(c["C"], cfg["mdn_hidden"], rng_for("e115-mdn-init", "calcium", ds, c["C"], seed, n)), c["version"], dev)
    (Wv, Sv), (Wt, St) = sp["val"], sp["test"]
    return _recording(dev, k0, grid, w, W, S, c["ladder"], (Wv, Sv, e88.noises("e88-val-noise", ds, seed, Wv.shape)),
                      (Wt, St, e88.noises("e88-test-noise", ds, seed, Wt.shape)))


CELL = dict(main=cell_main, clean=cell_clean, curves=cell_curves, shapes=cell_shapes, temps=cell_temps, hairpin=cell_hairpin, calcium=cell_calcium)
KEYS = ("part", "dataset", "d", "n", "seed", "arm", "C", "version", "name")


def _cell(args):
    cfg, c = args
    torch.set_num_threads(int(cfg["torch_threads"]))
    t0, dev, base = time.time(), _device(cfg), {k: c.get(k, "") for k in KEYS}
    try:
        row = {**base, **CELL[c["kind"]](cfg, dev, c), "failed": 0, "note": ""}
    except FloatingPointError as exc:                                   # counted, as in the sources
        row = {**base, "failed": 1, "note": f"FloatingPointError: {exc}"}
    row.update(wall=time.time() - t0, device=torch.cuda.get_device_name(dev) if dev.startswith("cuda") else dev)
    print(f"  [E152] {_key(args)}: dsm {row.get('dsm', np.nan):.5f} excess {row.get('excess', np.nan):.3e} "
          f"ck {row.get('checkpoint')} of {row.get('last')} {row.get('stop')} {row['wall']:.0f} s", flush=True)
    return [row]


def _key(args):
    c = args[1]
    return "_".join(str(c[k]) for k in ("part", "dataset", "d", "n", "name", "seed"))


# --------------------------------------------------------------------------------------------- the lists of cells

def cells(cfg, part) -> list[dict]:
    lad, own = cfg["ladders"], cfg["ladders"]["own"]

    def one(kind, ds, d, n, seed, arm, ladder, C="", version="", **k):
        name = arm if arm != "mdn" else f"mdn{C}{version}"
        return dict(part=part, kind=kind, dataset=ds, d=d, n=n, seed=seed, arm=arm, C=C, version=version, name=name, ladder=tuple(ladder), **k)

    def mdns(kind, ds, n, seed, ladder, Cs):
        return [one(kind, ds, 32, n, seed, "mdn", own if v == "own" else ladder, C, v) for C in Cs for v in ("own", "shared")]
    Cs = cfg["components"]
    if part == "main":
        out = [one("main", ds, d, n, s, a, lad["main"]) for ds in ("laplace", "field") for d, ns in cfg["main_sizes"].items()
               for n in ns for s in cfg["main_seeds"] for a in ("neural", "mixture")]
    elif part == "clean":
        out = [one("clean", ds, d, n, s, "neural", lad["main"]) for ds in ("laplace", "field") for d in sorted(cfg["main_sizes"])[:1]
               for n in cfg["main_sizes"][d] for s in cfg["main_seeds"]]
    elif part == "curves":
        out = [one("curves", "laplace", max(cfg["main_sizes"]) if cfg["curve_n"] < 100 else 32, cfg["curve_n"], s, a, lad["curves"])
               for s in cfg["curve_seeds"] for a in ("neural", "mixture")]
    elif part == "shapes":
        out = [c for n in cfg["shape_sizes"] for s in cfg["shape_seeds"] for c in
               [one("shapes", "laplace", 32, n, s, a, lad["shapes"]) for a in ("neural", "mixture")] + mdns("shapes", "laplace", n, s, lad["shapes"], Cs)]
    elif part == "temps":
        n = cfg["temps_n"]
        out = [c for ds in e95.CELLS for s in cfg["temps_seeds"] for c in
               [one("temps", ds, 32, n, s, "neural", lad["temps"])] + mdns("temps", ds, n, s, lad["temps"], (e33.SETTINGS["mdn_components"],))]
    elif part == "hairpin":
        out = [one("hairpin", "hairpin", 32, n, s, "neural", lad["recordings"]) for n in cfg["hairpin_sizes"] for s in cfg["hairpin_seeds"]]
        out += [c for n in cfg["hairpin_mdn_sizes"] for s in cfg["hairpin_seeds"] for c in mdns("hairpin", "hairpin", n, s, lad["recordings"], Cs)]
    elif part == "calcium":
        out = [one("calcium", ds, 32, n, s, "neural", lad["recordings"]) for ds in cfg["calcium_sets"] for n in cfg["calcium_sizes"]
               for s in cfg["calcium_seeds"]]
        ds, ns = cfg["calcium_mdn"]
        out += [c for n in ns for s in cfg["calcium_seeds"] for c in mdns("calcium", ds, n, s, lad["recordings"], Cs)]
    else:                                                               # old cells, old settings
        L30, L56 = e56.LADDER[:13], e56.LADDER
        out = [one("main", "laplace", 32, 512, 1, "neural", L93, fresh=False), one("main", "field", 32, 128, 2, "neural", L93, fresh=False),
               one("main", "laplace", 32, 2048, 0, "mixture", L93), one("shapes", "laplace", 32, 128, 0, "mixture", L30, rule="risk"),
               one("shapes", "laplace", 32, 128, 0, "mdn", L30, 4, "own", rule="risk"), one("temps", "T1_iso_L32", 32, 2048, 0, "mdn", L93, 4, "own"),
               one("hairpin", "hairpin", 32, 64, 0, "neural", L56), one("calcium", 7, 32, 128, 0, "neural", L56)]
        if cfg["_quick"]:
            out = [dict(c, d=8 if c["kind"] == "main" else 32, n=16 if c["kind"] != "shapes" else 32, ladder=(2, 4)) for c in out]
        out = [dict(c, name=f"{c['kind']}-{c['name']}") for c in out]
    return out


def run_part(cfg, part, out, workers):
    todo = sorted(cells(cfg, part), key=lambda c: -c["n"] * c["d"] * max(c["ladder"]))        # the longest first
    write_csv(Path(out) / f"{part}.csv", run_cells([(cfg, c) for c in todo], _cell, workers, out, f"{part}.csv", key=_key))


PARTS = ("check", "main", "clean", "curves", "shapes", "temps", "hairpin", "calcium")


def main() -> None:
    parser = experiment_parser("e152_em_kernels", "the paper's EM kernels, repaired and run long enough")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = apply_overrides({**SETTINGS, **(QUICK if args.quick else {})}, args.set)
    parts = {p: (p, None) for p in PARTS}
    if args.list_parts:
        print("\n".join(parts))
        return
    selected = select_parts(parts, args.only)
    out = ensure_dir(args.output_dir)
    cfg.update(_quick=bool(args.quick), _out=str(out))
    if cfg["device"] == "cuda" and not torch.cuda.is_available():
        raise SystemExit("no GPU: pass --set \"device='cpu'\" to run on the CPU")
    resolved = {"quick": args.quick, "parts": list(selected), "overrides": args.set, **cfg}
    write_json(out / f"params_{'_'.join(selected) if args.only else 'all'}.json", {**resolved, **provenance(resolved)})
    for p in selected:
        print(f"[{p}] {len(cells(cfg, p))} fits", flush=True)
        run_part(cfg, p, out, args.workers)


if __name__ == "__main__":
    main()
