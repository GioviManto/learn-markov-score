#!/usr/bin/env python
"""E151 — near-copies of the training windows at the checkpoint we use, every data set, with E147's networks.

E114's count (its metrics, noise tags and control, imported) for the networks of the length and generation figures, loaded
as in E148. Nothing is trained and the kernels are not run again.

PREDECLARED in experiments/registry/E151.json before this file was written.

    python experiments/e151_copies_selected.py --quick --set "e147='outputs/E147_quick'" --output-dir outputs/E151_quick
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e106_real_chains as e106  # noqa: E402
import e109_generation_paper as e109  # noqa: E402
import e110_long_sequences as e110  # noqa: E402
import e114_memorization_all as e114  # noqa: E402
import e119_fair_length as e119  # noqa: E402
import e148_paper_length_gen as e148  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

L = 32
SETTINGS = dict(e148.SETTINGS, copy_cells=(
    ("laplace", 0, (2048, 32), tuple(range(8))), ("field", 0, (2048, 32), tuple(range(8))), ("hairpin", 0, (256, 16), tuple(range(8))),
    ("calcium", 7, (512, 16), (0, 1, 2, 3)), ("alanine", 0, (4096, 16), (0, 1, 2, 3))))
QUICK = dict(e148.QUICK, copy_cells=(("laplace", 0, (32,), (0,)), ("hairpin", 0, (16,), (0,))))


def real_windows(cfg, ds, k, seed, n) -> dict:
    """Training windows A, as many new windows N (E114's), the held-out control C."""
    m = int(cfg["n_gen"][e109.DIM[ds]][0])
    if ds in e110.SYNTH:
        D = e119.setup(cfg, ds, k, seed, n)
        draw = D["reference"]                                         # fresh draws of the true chain
        N = draw(L, max(len(D["A"]), 2), rng_for("e114-new", ds, k, seed, n, L))
        return dict(A=D["A"], N=N, C=draw(L, m, rng_for("e114-control", ds, k, seed, n, L)))
    if ds == "alanine":
        D = e119.setup(cfg, ds, k, seed, n)
        c106 = dict(e106.SETTINGS, data_dir=cfg["e106_dir"], **cfg["e106_overrides"])
        C = e106.windows(e106.load(c106, "alanine")["val"], L, L)
    else:
        D = e109.SETUP[ds](cfg, ds, k, seed, n)
        C = D["heldout"](L)
    return dict(A=D["A"], N=D["reference"](L, m, rng_for("e110-ref", ds, k, seed, n, L)), C=C)


def _cell(args):
    cfg, ds, k, seed, n = args
    e148._threads(cfg)
    base = dict(dataset=ds, k=k, seed=seed, n=n)
    W = real_windows(cfg, ds, k, seed, n)
    A, m = np.asarray(W["A"], float), int(cfg["n_gen"][e109.DIM[ds]][0])
    shape = (m, L) if e109.DIM[ds] == 1 else (m, L, 2)
    ladder = np.geomspace(cfg["t_max"], cfg["t_min"], int(cfg["gen_steps"]) + 1)
    nets, info = e148.load_networks(cfg, ds, k, seed, n)
    rows = e148.info_row(base, info)

    def score(arm, G, t0):
        mem = e114.memorization(G, A, W["N"], rng_for("e114-match", ds, k, seed, n, arm))
        rows.append({**base, "kind": "copies", "arm": arm, "L": L, **mem, "wall": time.time() - t0})
        print(f"  [E151] {ds} s{seed} n={n:>4} {arm:12s} copies={mem['frac_mem']:.4f} ratio={mem['med_ratio']:.3f}", flush=True)

    for arm, net in nets.items():
        t0 = time.time()
        score(arm, e109.generate(e110.chunked(net, L, cfg["attn_budget"]), shape, ladder, rng_for("e110-gen-noise", ds, k, seed, n, L)), t0)
    if W["C"] is not None and len(W["C"]) >= 2:
        score("control", W["C"], time.time())
    return rows


def main() -> None:
    parser = experiment_parser("e151_copies_selected", "near-copies at the selected checkpoint, E147's networks")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    if not (Path(cfg["e147"]) / "nets.csv").exists():
        raise SystemExit("set e147 to E147's output folder: --set \"e147='...'\"")
    out = ensure_dir(args.output_dir)
    resolved = {"quick": args.quick, "overrides": args.set, **cfg}
    write_json(out / "params_all.json", {**resolved, **provenance(resolved)})
    cells = [(cfg, ds, k, s, n) for ds, k, sizes, seeds in cfg["copy_cells"] for n in sizes for s in seeds]
    print(f"[copies] {len(cells)} cells", flush=True)
    write_csv(out / "copies.csv", run_cells(cells, _cell, args.workers, out, "copies.csv",
                                            key=lambda c: f"{c[1]}_k{c[2]}_s{c[3]}_n{c[4]}"))


if __name__ == "__main__":
    main()
