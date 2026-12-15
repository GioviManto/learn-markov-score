#!/usr/bin/env python
"""E122 — Garnier-Brun et al.'s (2026) sample-split and U-turn tests on E117's models (registry E122.json).

Their App. A.2-A.3 and B.4, on our two cells families (laplace n = 32-2048, hairpin n = 16, 64), all four arms, seeds 0-3:

split    model A is E117's (its training windows, recipe and seeds, imported); model B is the same recipe, same
         initialisation and same minibatch seeds, trained on as many windows disjoint from A's (laplace: fresh chains;
         hairpin: windows of the training recording that share no site with any of A's). At every checkpoint:
           score level (A.2): cosine similarity of the two noise predictions eps = (x - alpha m) / sqrt(Delta) on the
             same noisy inputs, at t/T = 0.1, 0.15, 0.3, for A's training windows, B's and held-out windows; on laplace
             also each model against the exact noise prediction (BP with the true kernel);
           sample level (A.3): 256 windows from each model from the SAME starting noise and reverse-process noise
             (one rng tag per cell, shared by every arm and checkpoint); mean cosine similarity of the paired samples,
             their per-site RMS distance and the same for a shuffled pairing (independent samples); on laplace also each
             model against the exact sampler run from the same noise.
uturn    (B.4) at model A's selected and last checkpoints: min(n, 64) training windows and 64 held-out windows, noised to
         t/T = 0.1, 0.25, 0.5 eight times each, then run back to t = 0.005 with the model; per window the mean squared
         per-site distance to the clean window over the eight runs. On laplace the exact sampler does the same U-turns
         from the same noise (rows arm "oracle", in the kernel's task), so the reader can form their ratio.

The posterior mean of the sampler (E117's sampler_pm) is used everywhere, so that scores and samples come from the same
function. Model A's curve rows are E117's (G1).

    python experiments/e122_sample_split.py --quick --output-dir outputs/E122_quick --workers 2
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e117_memorization_dynamics as e117  # noqa: E402
import e109_generation_paper as e109  # noqa: E402
import e98_hairpin as e98  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from frozen_config import FROZEN  # noqa: E402
from markov_score import ancestral as an  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.priors import LaplaceAR1  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

T_MAX = 3.0
SETTINGS = dict(e117.SETTINGS, sizes={"laplace": (32, 128, 512, 2048), "hairpin": (16, 64)},
                score_t=(0.1 * T_MAX, 0.15 * T_MAX, 0.3 * T_MAX), n_score=256,
                uturn_t=(0.1 * T_MAX, 0.25 * T_MAX, 0.5 * T_MAX), n_uturn=64, uturn_reps=8)
QUICK = dict(e117.QUICK, score_t=(0.45,), n_score=16, uturn_t=(0.45,), n_uturn=4, uturn_reps=2)


# ============================================================================================ data

def disjoint_windows(cfg, ds, D, seed, n) -> np.ndarray:
    """B's training windows: as many as A's, sharing no site with them."""
    if ds == "laplace":
        prior, rng = LaplaceAR1(FROZEN.rho), rng_for("e122-B", "laplace", seed, n)
        return np.stack([prior.sample(rng, 32) for _ in range(n)])
    c98 = D["c98"]
    P = e98.train_pool(c98, D["data"])
    ia = rng_for("e98-train", seed, n).permutation(len(P))[: int(n)]          # E117's A (e98.train_set)
    assert np.array_equal(P[ia], D["A"])
    starts = np.arange(len(P)) * int(c98["stride"])
    free = np.flatnonzero(~(np.abs(starts[:, None] - starts[ia][None, :]) < P.shape[1]).any(1))
    if len(free) < n:
        raise ValueError(f"hairpin n={n}: only {len(free)} windows disjoint from A")
    return P[free[rng_for("e122-B", "hairpin", seed, n).permutation(len(free))[: int(n)]]]


def data_b(D, ds, B) -> dict:
    out = dict(D, A=B)
    if ds == "laplace":
        out["data"] = dict(D["data"], A=B)        # E93's kernel_em reads data["A"]
    return out


def oracle_pm(D):
    """Laplace: the exact posterior mean (BP with the true kernel and its stationary law), on E93's grid."""
    prior = LaplaceAR1(FROZEN.rho)
    grid, w = D["data"]["grid"], D["data"]["w"]
    return e109.grid_pm(grid, w, prior.log_transition_matrix(grid), e109.stationary_log_density(prior, grid, w))


# ============================================================================================ measures

def eps(pm, X, t) -> np.ndarray:
    al, de = alpha_delta(t)
    return (X - al * pm(X, t)) / math.sqrt(de)


def cos_rows(a, b) -> np.ndarray:
    a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
    return (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-300)


def uturn(pm, X0, t, ladder, rng, reps) -> np.ndarray:
    """Per window of X0: mean over `reps` U-turns (noise to t, reverse process back to the bottom of the ladder) of the
    per-site squared distance to X0."""
    X = np.repeat(X0, reps, axis=0)
    al, de = alpha_delta(t)
    x = al * X + math.sqrt(de) * rng.standard_normal(X.shape)
    lv = [float(t)] + [float(v) for v in sorted(ladder, reverse=True) if v < t]
    for hi, lo in zip(lv[:-1], lv[1:]):
        x = an.bridge_step(x, pm(x, hi), hi, lo, rng)
    out = pm(x, lv[-1])
    return ((out - X) ** 2).mean(1).reshape(len(X0), reps).mean(1)


def at_or_before(steps, s):
    """The last saved checkpoint at or before s (a converged EM run stops saving)."""
    ok = [k for k in steps if k <= s]
    return max(ok) if ok else None


def score_sets(cfg, ds, D, B, seed, n) -> dict:
    M = int(cfg["n_score"])
    H = D["H"]
    sets = {"trainA": D["A"], "trainB": B, "held": H}
    return {k: W[e117._rows_to(W, M, f"e122-score-rows-{ds}-{k}-{seed}-{n}")] for k, W in sets.items()}


# ============================================================================================ one task

def _fit(cfg, ds, D, seed, n, arm):
    if arm == "kernel":
        return e117.fit_kernel(cfg, ds, D, seed, n)
    return e117.train_net(cfg, ds, D, seed, n, arm)


def _task(args):
    cfg, ds, n, seed, arm, out = args
    t0 = time.time()
    base = dict(dataset=ds, n=n, seed=seed, arm=arm)
    D = e117.data_of(cfg, ds, seed, n)
    B = disjoint_windows(cfg, ds, D, seed, n)
    try:
        cA, src_top = _fit(cfg, ds, D, seed, n, arm)
        cB, _ = _fit(cfg, ds, data_b(D, ds, B), seed, n, arm)
    except FloatingPointError as e:
        return [dict(**base, kind="fit", failed=1, error=str(e))]
    fit_wall = time.time() - t0
    rows, arrays = [], {}
    for ck, make in cA.items():                   # model A: E117's curve rows (G1) and its selected checkpoint
        try:
            tr, te, val, src = e117._scores(cfg, ds, D, arm, make())
        except FloatingPointError:
            tr = te = val = src = np.nan
        rows.append(dict(**base, kind="curve", step=ck, train_dsm=tr, test_dsm=te, val=val, source_test_dsm=src,
                         failed=0))
    src_rows = [r for r in rows if r["step"] <= src_top and np.isfinite(r["val"])]
    sel = min(src_rows, key=lambda r: r["val"])["step"] if src_rows else None
    last = max(cA)

    ladder = np.geomspace(cfg["t_max"], cfg["t_min"], int(cfg["gen_steps"]) + 1)
    m = int(cfg["n_gen"])
    sets = score_sets(cfg, ds, D, B, seed, n)
    orc = oracle_pm(D) if ds == "laplace" else None
    G_or = None
    if orc is not None:
        G_or = e109.generate(orc, (m, 32), ladder, rng_for("e122-gen", ds, seed, n))
    perm = rng_for("e122-shuffle", ds, seed, n).permutation(m)
    for ck in sorted(set(cA) | set(cB)):
        ka, kb = at_or_before(cA, ck), at_or_before(cB, ck)
        if ka is None or kb is None:
            continue
        try:
            pa = e117.sampler_pm(ds, arm, cA[ka]())
            pb = e117.sampler_pm(ds, arm, cB[kb]())
            for t in cfg["score_t"]:
                for name, W in sets.items():
                    X = W * alpha_delta(t)[0] + math.sqrt(alpha_delta(t)[1]) * \
                        rng_for("e122-score-noise", ds, seed, n, name, float(t)).standard_normal(W.shape)
                    ea, eb = eps(pa(len(X)), X, t), eps(pb(len(X)), X, t)
                    r = dict(**base, kind="score", step=ck, step_a=ka, step_b=kb, t=float(t), set=name,
                             cs_ab=float(cos_rows(ea, eb).mean()), mse_ab=float(((ea - eb) ** 2).mean()), failed=0)
                    if orc is not None:
                        eo = eps(orc, X, t)
                        r.update(cs_a_or=float(cos_rows(ea, eo).mean()), cs_b_or=float(cos_rows(eb, eo).mean()),
                                 mse_a_or=float(((ea - eo) ** 2).mean()))
                    rows.append(r)
            GA = e109.generate(pa(m), (m, 32), ladder, rng_for("e122-gen", ds, seed, n))
            GB = e109.generate(pb(m), (m, 32), ladder, rng_for("e122-gen", ds, seed, n))
        except FloatingPointError as e:
            rows.append(dict(**base, kind="sample", step=ck, failed=1, error=str(e)))
            continue
        r = dict(**base, kind="sample", step=ck, step_a=ka, step_b=kb, cs_ab=float(cos_rows(GA, GB).mean()),
                 rms_ab=float(np.sqrt(((GA - GB) ** 2).mean())), cs_shuf=float(cos_rows(GA, GB[perm]).mean()),
                 rms_shuf=float(np.sqrt(((GA - GB[perm]) ** 2).mean())), failed=0)
        if G_or is not None:
            r.update(cs_a_or=float(cos_rows(GA, G_or).mean()), cs_b_or=float(cos_rows(GB, G_or).mean()),
                     rms_a_or=float(np.sqrt(((GA - G_or) ** 2).mean())))
        rows.append(r)
        arrays[f"GA_{ck}"], arrays[f"GB_{ck}"] = GA.astype(np.float32), GB.astype(np.float32)

    k = int(cfg["n_uturn"])
    U = {"train": D["A"][: min(len(D["A"]), k)], "test": D["H"][:k]}
    todo = [(w, c) for w, c in (("selected", sel), ("last", last)) if c is not None]
    if orc is not None and arm == "kernel":
        todo.append(("oracle", None))
    for which, ck in todo:
        pm = orc if which == "oracle" else None
        if pm is None:
            pm_m = e117.sampler_pm(ds, arm, cA[ck]())
        for t in cfg["uturn_t"]:
            for name, X0 in U.items():
                rng = rng_for("e122-uturn", ds, seed, n, name, float(t))
                try:
                    dist = uturn(pm if pm is not None else pm_m(len(X0) * int(cfg["uturn_reps"])), X0, t, ladder,
                                 rng, int(cfg["uturn_reps"]))
                except FloatingPointError as e:
                    rows.append(dict(**base, kind="uturn", which=which, step=ck, t=float(t), set=name, failed=1,
                                     error=str(e)))
                    continue
                rows.append(dict(**{**base, "arm": "oracle" if which == "oracle" else arm}, kind="uturn",
                                 which=which, step=ck, t=float(t), set=name, dist=float(dist.mean()),
                                 n_windows=len(X0), failed=0))
                arrays[f"uturn_{which}_{name}_t{t:.3f}"] = dist
    if G_or is not None:
        arrays["G_oracle"] = G_or.astype(np.float32)
    np.savez_compressed(ensure_dir(Path(out) / "arrays") / f"{ds}_n{n}_s{seed}_{arm}.npz", **arrays)
    rows.append(dict(**base, kind="fit", selected=sel, last=last, source_top=src_top, fit_wall=fit_wall,
                     wall=time.time() - t0, failed=0))
    smp = [r for r in rows if r["kind"] == "sample" and not r.get("failed")]
    print(f"  [E122] {ds} n={n} s={seed} {arm:11s} sel {sel} last {last}; sample cs_ab "
          + " ".join(f"{r['step']}:{r['cs_ab']:.2f}" for r in smp) + f" ({time.time() - t0:.0f} s)", flush=True)
    return rows


def part(cfg, out, workers, ds):
    tasks = [(cfg, ds, n, s, a, str(out)) for (_, _, n, s, a) in e117._tasks(cfg, ds)]
    rows = run_cells(tasks, _task, workers, out, f"{ds}.csv", key=lambda c: f"{c[1]}_n{c[2]}_s{c[3]}_{c[4]}")
    write_csv(Path(out) / f"{ds}.csv", rows)


def main() -> None:
    parser = experiment_parser("e122_sample_split", "sample-split and U-turn tests on E117's models")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {ds: (f"{ds}: sample split and U-turns", lambda c, o, ds=ds: part(c, o, w, ds))
             for ds in ("laplace", "hairpin")}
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
