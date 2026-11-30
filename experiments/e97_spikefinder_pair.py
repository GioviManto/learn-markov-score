#!/usr/bin/env python
"""E97 — the pair-state repair on real calcium imaging (Spikefinder): a second-order kernel by EM through pair-state BP.

Data, splits, sizes, validation and test windows, test noise and the DSM metric are E96's (E88's machinery and RNG tags,
experiments/e88_spikefinder.py), so the two arms here join E96's comparison:

    pair    the two-lag mixture a_t = phi1 a_{t-1} + phi2 a_{t-2} + eps, eps a C = 8 Gaussian mixture (markov_score.ar2_kernel),
            EM through pair-state BP (markov_score.pair_bp) on 141 points over [-14, 14], from one noisy view per window at its
            neuron's t0, the kernel's own stationary pair law as initial law, E62's ladder, selection on the validation DSM loss
    pair0   the same with phi2 held at 0 (the first-order shift mixture through the same machinery): the control

The score of y = alpha_s F + sqrt(Delta_s) xi comes from pair-state BP on c with emission variance alpha_s^2 sigma^2 + Delta_s.
For seed 0 and n = 512 the selected kernel is also rescored on 201 points over the first 256 test windows (gate G2).

PREDECLARED in experiments/registry/E97.json (G1-G3, P1-P4, D1-D3) before this file was written.

    python experiments/e97_spikefinder_pair.py --quick --output-dir outputs/E97_quick --workers 4
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e88_spikefinder as e88  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score.ar2_kernel import Ar2MixtureKernel, fit_pair_em  # noqa: E402
from markov_score.bp_grid import make_grid  # noqa: E402
from markov_score.noising import alpha_delta  # noqa: E402
from markov_score.pair_bp import pair_bp_batch, stationary_pair  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

T_SCHEDULE = e88.T_SCHEDULE
RERUN_CELLS = Path(__file__).resolve().parent / "e97_rerun_cells.txt"
ARMS = ("pair", "pair0")
SETTINGS = dict(e88.SETTINGS, seeds=(0, 1, 2, 3), sizes=(512, 256, 128, 64, 32, 16), arms=ARMS, components=8,
                pair_grid=141, check_grid=201, check_windows=256, check_seed=0, check_n=512,
                pair_ladder=(10, 20, 40, 80, 120, 160, 220, 300), rerun=False)
QUICK = dict(e88.QUICK, seeds=(0,), sizes=(32,), arms=ARMS, pair_grid=41, check_grid=61, check_windows=16, check_n=32,
             pair_ladder=(2, 4))


def _finite_kernel(k) -> bool:
    return bool(np.all(np.isfinite(np.asarray(k.theta, float))))


def pair_dsm(kernel, grid, w, W, S, xi) -> dict[float, float]:
    """Mean (xi - xi_hat)^2 per level, as e88.kernel_dsm, with pair-state BP; a non-finite posterior is a FloatingPointError."""
    if not _finite_kernel(kernel):
        raise FloatingPointError("non-finite kernel parameters")
    lk2 = kernel.log_k2(grid, w)
    log_mu2 = np.log(np.maximum(stationary_pair(lk2, w), 1e-300))
    out = {}
    for t in T_SCHEDULE:
        al, de = alpha_delta(t)
        Y = al * W + np.sqrt(de) * xi[t]
        tot = 0.0
        for s, ix in e88._groups_by_sigma(S):
            v = al * al * s * s + de
            with np.errstate(all="ignore"):
                m, _ = pair_bp_batch(grid, w, lk2, Y[ix], al, v, log_mu2)
            if not np.all(np.isfinite(m)):
                raise FloatingPointError(f"pair BP lost mass at t = {t}")
            xh = np.sqrt(de) * (Y[ix] - al * m) / v
            tot += float(((xi[t][ix] - xh) ** 2).sum())
        out[t] = tot / W.size
    return out


def _cell(args):
    cfg, k, seed, n, arm = args
    try:
        return _cell_body(args)
    except FloatingPointError as e:
        return [dict(dataset=k, seed=seed, n_req=n, arm=arm, metric="failed", level=-1, value=np.nan, failed=1, error=str(e))]


def _cell_body(args):
    cfg, k, seed, n, arm = args
    t0 = time.time()
    neurons = e88.load_dataset(cfg, k)
    sp = e88.split(cfg, k, seed, neurons)
    W, S = e88.train_set(cfg, k, seed, n, sp)
    grid, w = make_grid(cfg["half_width"], int(cfg["pair_grid"]))
    k0 = Ar2MixtureKernel.init(int(cfg["components"]), rho=cfg["em_init_rho"], var=cfg["em_init_var"],
                               rng=rng_for("e97-init", k, seed, n, arm), fix_phi2=(arm == "pair0"))
    ladder = tuple(int(c) for c in cfg["pair_ladder"])
    with np.errstate(all="ignore"):
        saved, sec_iter = fit_pair_em(k0, grid, w, e88.em_groups(W, S), set(ladder))
    t_fit = time.time() - t0
    Wv, Sv = sp["val"]
    xi_v = e88.noises("e88-val-noise", k, seed, Wv.shape)
    curve, best, best_v = {}, None, np.inf
    for it in sorted(saved):
        try:
            v = float(np.mean(list(pair_dsm(saved[it], grid, w, Wv, Sv, xi_v).values())))
        except FloatingPointError:
            v = np.inf
        curve[it] = v
        if v < best_v:
            best, best_v = it, v
    if best is None:
        raise FloatingPointError("every checkpoint lost mass on the validation windows")
    t_val = time.time() - t0 - t_fit
    kb = saved[best]
    Wt, St = sp["test"]
    xi_t = e88.noises("e88-test-noise", k, seed, Wt.shape)
    per = pair_dsm(kb, grid, w, Wt, St, xi_t)
    check = np.nan
    if int(seed) == int(cfg["check_seed"]) and int(n) == int(cfg["check_n"]):
        m = int(cfg["check_windows"])
        sub = {t: x[:m] for t, x in xi_t.items()}
        coarse = np.mean(list(pair_dsm(kb, grid, w, Wt[:m], St[:m], sub).values()))
        g2, w2 = make_grid(cfg["half_width"], int(cfg["check_grid"]))
        fine = np.mean(list(pair_dsm(kb, g2, w2, Wt[:m], St[:m], sub).values()))
        check = float(abs(coarse - fine) / fine)
    base = dict(dataset=k, seed=seed, n_req=n, n_train=len(W), arm=arm, checkpoint=best, at_cap=int(best == max(saved)),
                n_params=int(len(kb.theta)) - int(arm == "pair0"), wall=time.time() - t0, wall_fit=t_fit, wall_val=t_val,
                sec_per_iter=sec_iter, sigma_med=float(np.median(S)), phi1=float(kb.phi[0]), phi2=float(kb.phi[1]),
                grid_check=check, failed=0, val_curve=";".join(f"{a}:{b:.6f}" for a, b in sorted(curve.items())),
                theta=";".join(f"{x:.10g}" for x in np.asarray(kb.theta, float)))
    rows = [{**base, "metric": "dsm", "level": t, "value": v} for t, v in per.items()]
    rows.append({**base, "metric": "dsm", "level": -1, "value": float(np.mean(list(per.values())))})
    return rows


def part_kernels(cfg, out, workers):
    cells = [(cfg, k, s, n, a) for n in sorted(cfg["sizes"], reverse=True) for a in cfg["arms"]
             for k in cfg["datasets"] for s in cfg["seeds"]]
    if cfg.get("rerun"):        # amendment A1: only the cells that failed on 25-26 Nov (RERUN_CELLS), same seeds/RNG tags
        keep = set(RERUN_CELLS.read_text().split())
        cells = [c for c in cells if f"d{c[1]}_s{c[2]}_n{c[3]}_{c[4]}" in keep]
        assert len(cells) == len(keep), (len(cells), len(keep))
    write_csv(Path(out) / "kernels.csv", run_cells(cells, _cell, workers, out, "kernels.csv",
                                                   key=lambda c: f"d{c[1]}_s{c[2]}_n{c[3]}_{c[4]}"))


def main() -> None:
    parser = experiment_parser("e97_spikefinder_pair", "Real calcium imaging: the pair-state kernel by EM")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"kernels": ("pair and pair0 by EM through pair-state BP", lambda c, o: part_kernels(c, o, w))}
    if args.list_parts:
        print("\n".join(parts)); return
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
