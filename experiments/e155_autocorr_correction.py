#!/usr/bin/env python
"""E155 — one general correction of the first-order kernel, from the data's autocorrelation, on every data set.

    eps = eps_BP + sqrt(Delta) [ (Sigma_t + alpha^2 G)^-1 - Sigma_t^-1 ] (x - alpha m)        (markov_score.autocorr_correction)

G holds seven numbers, the same at every noise level: the gap between the training sequences' autocorrelation and the chain's, averaged
in octave bins of the distance. How many bins are kept (the reach) is chosen on the validation set; reach 0 is the kernel. Nothing is
trained. Arms: kernel, corr, corr_all, corr_fit, filter, power (registry). Kernels: E129 (fgn, maximum likelihood; the six H it lacks
are fitted here with its code) and E152 (all others, EM). Data, bundles and noise are those of E83, E93, E98 and E88, imported.

Parts
-----
fgn    eleven H, n 2048: excess DSM on E145's test sequences, and generation
rest   laplace, field, hairpin, calcium with E152's kernels (--set "e152='...'")

PREDECLARED in experiments/registry/E155.json (G1-G4, P1-P8, D1-D4) before this file was written.

    python experiments/e155_autocorr_correction.py --quick --only fgn --output-dir outputs/E155_quick --workers 2
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e03_baselines as e03  # noqa: E402
import e83_fgn as e83  # noqa: E402
import e88_spikefinder as e88  # noqa: E402
import e93_alpha_scaling as e93  # noqa: E402
import e96_spikefinder_arms as e96  # noqa: E402
import e98_hairpin as e98  # noqa: E402
import e100_calcium_residual as e100  # noqa: E402
import e109_generation_paper as e109  # noqa: E402
import e129_marc_benchmarks as e129  # noqa: E402
import e132_linear_correction as e132  # noqa: E402
import e136_least_squares_correction as e136  # noqa: E402
import e137_global_correctors as e137  # noqa: E402
import e152_em_kernels as e152  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score import autocorr_correction as ac  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402
from markov_score.energy_kernel import NeuralEnergyKernel  # noqa: E402
from markov_score.em import clean_statistics  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

T_SCHEDULE = e83.T_SCHEDULE
ARMS = ("kernel", "corr", "corr_all", "corr_fit", "filter", "power")
SETTINGS = dict(
    e129={**e129.SETTINGS}, cells93={**e152.SETTINGS["cells93"]}, e98={**e98.SETTINGS}, e96={**e96.SETTINGS}, e152="", torch_threads=1,
    hurst=(0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 0.9), fgn_seeds=tuple(range(8)), gen=(1024, 32), gen_power=(0.4, 0.45, 0.5, 0.55, 0.6),
    families=("laplace", "field", "hairpin", "calcium"), synth_sizes=(32, 128, 512, 2048, 8192, 32768), hairpin_sizes=(16, 32, 64, 128, 256),
    calcium_sizes=(16, 32, 64, 128, 256, 512), calcium_sets=tuple(range(1, 11)), seeds=tuple(range(8)), calcium_seeds=(0, 1, 2, 3),
    ls_rows=16384, ls_draws=8)
QUICK = dict(
    e129={**e129.SETTINGS, **e129.QUICK, "n_val": 16, "n_test": 16}, cells93={**e152.SETTINGS["cells93"], **e152.QUICK["cells93"]},
    e98={**e98.SETTINGS, **e98.QUICK}, e96={**e96.SETTINGS, **e96.QUICK}, hurst=(0.7,), fgn_seeds=(0,), gen=(8, 32), synth_sizes=(32,), hairpin_sizes=(32,),
    calcium_sizes=(16,), calcium_sets=(7,), seeds=(0,), calcium_seeds=(0,), ls_rows=64, ls_draws=1)


# ============================================================================================ what a data set gives

class Bundle:
    """Noisy sequences of every level with BP's prediction and the target: the exact prediction (excess DSM) or the noise (DSM)."""

    def __init__(self, D, items):
        self.items = [(t, X, e100.eps_bp(D["grid"], D["w"], D["lk"], D["mu"], X, t, S), z, S) for t, X, z, S in items]

    def loss(self, r=None) -> np.ndarray:
        """Mean squared error per level of BP's prediction plus r(X, t, S)."""
        return np.array([np.mean(((e if r is None else e + r(X, t, S)) - z) ** 2) for t, X, e, z, S in self.items])


def exact_items(bundle):
    """(t, X, exact noise prediction, 0) from a synthetic bundle (X, exact posterior mean)."""
    for t in T_SCHEDULE:
        X, m = bundle[t]
        al, de = alpha_delta(t)
        yield t, X, (X - al * m) / np.sqrt(de), 0.0


def noisy_items(W, S, xi):
    for t in T_SCHEDULE:
        al, de = alpha_delta(t)
        yield t, al * W + np.sqrt(de) * xi[t], xi[t], S


def fgn_kernel(c, H, seed, grid, w, A, val):
    """E129's direct kernel: the frozen theta where E129 has it, else the same fit and choice."""
    import csv
    csv.field_size_limit(sys.maxsize)
    n = int(c["n_fgn"])
    hid, hw = int(c["energy_hidden"]), float(c["e_half_width"])
    with e132.E129_DIRECT.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if float(r["hurst"]) == H and int(r["seed"]) == seed and int(r["n"]) == n]
    if rows:
        k = NeuralEnergyKernel.from_theta([float(x) for x in rows[0]["theta"].split(";")], hid, hw)
        return k, dict(source="E129", frozen=float(rows[0]["test_risk"]), checkpoint=int(rows[0]["checkpoint"]))
    t0, ck = time.time(), {int(x) for x in c["energy_ladder"]}
    saved, _ = e129.e58.fit_clean_ladder(e129.energy0(c, "e129-energy-init", H, seed), grid, clean_statistics(grid, A), ck)
    best, best_v, curve = e129.select(saved, lambda k: e129._risk(k.log_transition_matrix(grid), grid, w, val))
    k, info = e129.fit_info(saved, best, best_v, curve, t0)
    return k, dict(source="fitted here", frozen=np.nan, **info)


def fgn(cfg, H, seed, n):
    c = cfg["e129"]
    val, test = e83.bundle(c, "val", H, seed), e83.bundle(c, "test", H, seed)
    A = e83.sample(H, rng_for("e83-train", H, seed, n), n)
    grid, w = make_grid(c["e_half_width"], int(c["e_grid_size"]))
    k, info = fgn_kernel(c, H, seed, grid, w, A, val)
    lk = k.log_transition_matrix(grid)
    info.update(metric="excess", replay=e129._risk(lk, grid, w, test), test_bundle=e03._bundle_hash(test))
    D = dict(grid=grid, w=w, lk=lk, mu=None, A=A, S=np.zeros(len(A)), info=info)
    return D, exact_items(val), exact_items(test)


def e152_row(cfg, part, ds, n, seed) -> dict:
    import pandas as pd
    d = pd.read_csv(Path(cfg["e152"]) / f"{part}.csv", low_memory=False, dtype={"dataset": str})
    q = d[(d.dataset == str(ds)) & (d.d == 32) & (d.n == n) & (d.seed == seed) & (d.arm == "neural") & (d.failed == 0)]
    if len(q) != 1:
        raise KeyError(f"E152 holds {len(q)} neural kernels for {(part, ds, n, seed)}")
    return q.iloc[0].to_dict()


def _e152_kernel(r, hidden, half_width):
    return NeuralEnergyKernel.from_theta([float(x) for x in r["theta"].split(";")], int(hidden), float(half_width))


def synthetic(cfg, ds, seed, n):
    c = cfg["cells93"]
    data, r = e93.make_data(c, ds, 32, seed, n), e152_row(cfg, "main", ds, n, seed)
    k = _e152_kernel(r, 16, c["half_width"])
    mu = data["mu_fn"](k) if data["mu_fn"] is not None else None
    D = dict(grid=data["grid"], w=data["w"], lk=k.log_transition_matrix(data["grid"]), mu=mu, A=data["A"], S=np.zeros(len(data["A"])),
             info=dict(source="E152", metric="excess", frozen=float(r["excess"]), checkpoint=int(r["checkpoint"])))
    return D, exact_items(data["val"]), exact_items(data["test"])


def hairpin(cfg, _, seed, n):
    c, r = cfg["e98"], e152_row(cfg, "hairpin", "hairpin", n, seed)
    data = e98.load(c)
    grid, w = make_grid(c["half_width"], int(c["grid_size"]))
    A = e98.train_set(c, data, seed, n)
    parts = [noisy_items(W, e98.sig(data, W), xi) for W, xi in (e98.scored(c, data, p, seed) for p in ("val", "test"))]
    return dict(grid=grid, w=w, lk=_e152_kernel(r, c["energy_hidden"], c["half_width"]).log_transition_matrix(grid), mu=None, A=A, S=e98.sig(data, A),
                info=dict(source="E152", metric="dsm", frozen=float(r["dsm"]), checkpoint=int(r["checkpoint"]))), *parts


def calcium(cfg, k, seed, n):
    c, r = cfg["e96"], e152_row(cfg, "calcium", k, n, seed)
    sp = e88.split(c, k, seed, e88.load_dataset(c, k))
    A, S = e88.train_set(c, k, seed, n, sp)
    grid, w = make_grid(c["half_width"], int(c["grid_size"]))
    parts = [noisy_items(*sp[p], e88.noises(f"e88-{p}-noise", k, seed, sp[p][0].shape)) for p in ("val", "test")]
    return dict(grid=grid, w=w, lk=_e152_kernel(r, c["energy_hidden"], c["half_width"]).log_transition_matrix(grid), mu=None, A=A, S=S,
                info=dict(source="E152", metric="dsm", frozen=float(r["dsm"]), checkpoint=int(r["checkpoint"]))), *parts


# ============================================================================================ the arms

def least_squares(cfg, D, m, C, G, key):
    """From noisy copies of the training sequences, per level: the strength of the correction, the free filter, the power law."""
    A, S = D["A"], np.asarray(D["S"], float)
    K = max(1, min(int(cfg["ls_draws"]), int(cfg["ls_rows"]) // len(A)))
    A, S = np.tile(A, (K, 1)), np.tile(S, K)
    lam, free, power, betas = [], [], [], []
    for t in T_SCHEDULE:
        al, de = alpha_delta(t)
        X = al * A + np.sqrt(de) * rng_for("e155-ls", *key, t).standard_normal(A.shape)
        e = e100.eps_bp(D["grid"], D["w"], D["lk"], D["mu"], X, t, S)
        u = ac.correction(X, t, m, C, G, S)
        # E[u . z] = sqrt(Delta) tr M exactly (Stein), instead of the drawn noise, as in E136's filter
        uz = sum(np.sum(S == s) * np.sqrt(de) * np.trace(ac.correction_matrix(C, G, float(s) ** 2, t)) for s in np.unique(S))
        lam.append(float((uz - np.sum(u * e)) / np.sum(u * u)) if np.any(u) else 0.0)
        F, b = e137.filter_normal_equations(X, e, np.sqrt(de))
        free.append(np.linalg.solve(F, b))
        f, beta = e137.shape_filter(F, b, "power", e137.BETAS)
        power.append(f)
        betas.append(beta)
    return np.array(lam), np.array(free), np.array(power), betas


def by_level(coefs, t):
    i, j, f = e136.level_weights(t)
    return (1 - f) * coefs[i] + f * coefs[j]


def corrections(cfg, D, val: Bundle, key) -> tuple[dict, dict]:
    """The function r(X, t, S) of every arm and what was chosen for it."""
    A = np.asarray(D["A"], float)
    d = A.shape[1]
    m, C = ac.chain_moments(D["grid"], D["w"], D["lk"], D["mu"], d)
    g = ac.binned_gap(A, m, C, float(np.mean(np.asarray(D["S"], float) ** 2)))

    def corr(reach):
        G = ac.gap_matrix(g, d, reach)
        return None if reach == 0 else lambda X, t, S: ac.correction(X, t, m, C, G, S)
    curve = [float(val.loss(corr(r)).mean()) for r in range(len(g) + 1)]
    reach = int(np.argmin(curve))
    G = ac.gap_matrix(g, d)
    lam, free, power, betas = least_squares(cfg, D, m, C, G, key)
    arms = {"kernel": None, "corr": corr(reach), "corr_all": corr(len(g)),
            "corr_fit": lambda X, t, S: by_level(lam, t) * ac.correction(X, t, m, C, G, S),
            "filter": lambda X, t, S: e136.apply_filter(X, by_level(free, t)), "power": lambda X, t, S: e136.apply_filter(X, by_level(power, t))}
    txt = lambda v: ";".join(f"{x:.8g}" for x in np.ravel(v))                              # noqa: E731
    return arms, dict(reach=reach, gap=txt(g), val_by_reach=txt(curve), strength=txt(lam), betas=txt(betas), chain_mean=float(m.mean()),
                      chain_acov=txt([np.diagonal(C, r).mean() for r in range(d)]))


def generated(cfg, D, r, shape, key) -> dict:
    """Second moments C(0..d-1) and variance per site of sequences sampled with BP plus r (E100's sampler, same random numbers per arm)."""
    c = cfg["e129"]

    def pm(X, t):
        al, de = alpha_delta(t)
        e = e100.eps_bp(D["grid"], D["w"], D["lk"], D["mu"], X, t, 0.0)
        return (X - np.sqrt(de) * (e if r is None else e + r(X, t, 0.0))) / al
    Y = e109.generate(pm, shape, e129.ladder(c), rng_for("e155-gen", *key))
    return dict(gen_mean=float(Y.mean()), gen_acov=";".join(f"{np.mean(Y[:, :Y.shape[1] - j] * Y[:, j:]):.8g}" for j in range(Y.shape[1])))


FAMILY = {"fgn": fgn, "laplace": lambda c, _, s, n: synthetic(c, "laplace", s, n), "field": lambda c, _, s, n: synthetic(c, "field", s, n),
          "hairpin": hairpin, "calcium": calcium}


def _cell(args):
    cfg, fam, key, seed, n = args
    import torch
    torch.set_num_threads(int(cfg["torch_threads"]))
    t0 = time.time()
    D, val, test = FAMILY[fam](cfg, key, seed, n)
    val, test = Bundle(D, val), Bundle(D, test)
    arms, chosen = corrections(cfg, D, val, (fam, key, seed, n))
    rows = []
    for a, r in arms.items():
        per = test.loss(r)
        row = dict(family=fam, key=key, seed=seed, n=n, arm=a, value=float(per.mean()), levels=";".join(f"{v:.8g}" for v in per))
        if a == "kernel":
            row.update(D["info"], **chosen)
        if fam == "fgn" and (a in ("kernel", "corr") or a == "power" and key in cfg["gen_power"]):
            row.update(generated(cfg, D, r, cfg["gen"], (key, seed)))
        rows.append(row)
    v = {r["arm"]: r["value"] for r in rows}
    print(f"  [E155] {fam} {key} s={seed} n={n} reach {chosen['reach']} " + " ".join(f"{a} {x:.4e}" for a, x in v.items()) + f" ({time.time() - t0:.0f} s)",
          flush=True)
    return [{**r, "wall": time.time() - t0} for r in rows]


def cells(cfg, part) -> list:
    if part == "fgn":
        n = int(cfg["e129"]["n_fgn"])
        return [("fgn", float(H), int(s), n) for H in sorted(cfg["hurst"], key=lambda h: 0.4 <= h <= 0.6) for s in cfg["fgn_seeds"]]
    out = []
    for f in cfg["families"]:
        keys, sizes, seeds = {"hairpin": ((13.24,), cfg["hairpin_sizes"], cfg["seeds"]), "calcium": (cfg["calcium_sets"], cfg["calcium_sizes"], cfg["calcium_seeds"])}.get(
            f, ((0,), cfg["synth_sizes"], cfg["seeds"]))
        out += [(f, k, int(s), int(n)) for n in sorted(sizes, reverse=True) for k in keys for s in seeds]
    return out


def run_part(cfg, part, out, workers):
    c = cells(cfg, part)
    print(f"[{part}] {len(c)} cells", flush=True)
    write_csv(Path(out) / f"{part}.csv", run_cells([(cfg, *x) for x in c], _cell, workers, out, f"{part}.csv", key=lambda a: f"{a[1]}_{a[2]}_s{a[3]}_n{a[4]}"))


def main() -> None:
    parser = experiment_parser("e155_autocorr_correction", "a general correction of the kernel from the data's autocorrelation")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = apply_overrides({**SETTINGS, **(QUICK if args.quick else {})}, args.set)
    parts = {"fgn": ("fractional noise", None), "rest": ("laplace, field, hairpin, calcium", None)}
    if args.list_parts:
        print("\n".join(parts))
        return
    selected = select_parts(parts, args.only)
    if "rest" in selected and not Path(cfg["e152"] or "/nonexistent").is_dir():
        raise SystemExit("--set \"e152='FOLDER'\" is needed for the part rest")
    out = ensure_dir(args.output_dir)
    resolved = {"quick": args.quick, "parts": list(selected), "overrides": args.set, **cfg}
    write_json(out / f"params_{'_'.join(selected) if args.only else 'all'}.json", {**resolved, **provenance(resolved)})
    for p in selected:
        run_part(cfg, p, out, args.workers)


if __name__ == "__main__":
    main()
