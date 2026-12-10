#!/usr/bin/env python
"""E110 — long sequences: do models trained on windows of 32 denoise and generate windows of 128, 512 and 2048?

E109's datasets, kernels and transformers, imported from experiments/e109_generation_paper.py (not copied), plus

    window        the paper's window CNN (radius 4, width 64), trained by E109's continuous-level recipe (1-D data)
    tfm_d128/512  synthetic only: the paper's transformer trained on windows of 128 or 512, the same number of
                  training sites (n 32 / d windows)

For each (dataset, k, seed, n) cell:
    dsm   test DSM of every model at L = 32, 128, 512, 2048 (synthetic L <= 128: E93's own bundles via E109's setup;
          L >= 512: e93.make_data at L with n_test 128 and 32; real data: E109's test windows at L)
    gen   E64's sampler at every L, arms kernel, kernel_chain, transformer, window (+ tfm_d128, tfm_d512, oracle, exact
          on synthetic; heldout on real data where a validation window of length L exists), E109's metrics plus the
          long-range ones (acf_long_err to lag min(256, L/4), dwell_w1, dwell_ratio)

Samples of seed 0 at every L are kept (samples/), at most 16 per arm and length.

PREDECLARED in experiments/registry/E110.json (G1-G2, P1-P6, D1-D4) before this file was written.

    python experiments/e110_long_sequences.py --quick --output-dir outputs/E110_quick --workers 4
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e109_generation_paper as e109  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score import gen_metrics as gm  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

SYNTH = ("laplace", "field")
SETTINGS = dict(
    e109.SETTINGS,
    datasets=("alanine", "laplace", "field", "calcium", "hairpin"),
    calcium_sets=(7,),
    lengths=(32, 128, 512, 2048),
    n_gen={1: (1024, 256, 64, 16), 2: (256, 64, 16, 8)},
    long_tfm=(128, 512),
    n_test_long={512: 128, 2048: 32},
    window=dict(radius=4, width=64), window_lr=1e-3,
    acf_long_lags=256, dwell_min_runs=20, attn_budget=16e6, n_keep=16,
)
QUICK = dict(
    e109.QUICK,
    calcium_sets=(7,), lengths=(32, 64), n_gen={1: (32, 8), 2: (8, 4)}, long_tfm=(64,), n_test_long={64: 16},
    n_keep=4,
)


# ============================================================================================ long-range metrics

def _runs(X: np.ndarray, level: np.ndarray) -> np.ndarray:
    """Lengths of the runs on one side of `level`, per channel pooled, runs touching either end of a window excluded."""
    X = e109._channels(X)
    out = []
    for c in range(X.shape[2]):
        s = X[:, :, c] > level[c]
        for row in s:
            cut = np.flatnonzero(row[1:] != row[:-1]) + 1
            if len(cut) >= 2:
                out.append(np.diff(cut))                    # complete runs only: between the first and last switch
    return np.concatenate(out) if out else np.zeros(0)


def long_metrics(G: np.ndarray, R: np.ndarray, cfg) -> dict:
    Gc, Rc = e109._channels(G), e109._channels(R)
    L = Gc.shape[1]
    lags = max(1, min(int(cfg["acf_long_lags"]), L // 4))
    acf_long = float(np.max(np.abs(e109._acf(Gc, lags) - e109._acf(Rc, lags))))
    level = np.median(Rc, axis=(0, 1))
    rg, rr = _runs(Gc, level), _runs(Rc, level)
    ok = min(len(rg), len(rr)) >= int(cfg["dwell_min_runs"])
    return dict(acf_long_err=acf_long, acf_long_lags=lags, n_runs_gen=len(rg), n_runs_ref=len(rr),
                dwell_gen=float(rg.mean()) if len(rg) else np.nan, dwell_ref=float(rr.mean()) if len(rr) else np.nan,
                dwell_ratio=float(rg.mean() / rr.mean()) if ok else np.nan,
                dwell_w1=float(gm.wasserstein1_1d(rg, rr) / rr.mean()) if ok else np.nan)


# ============================================================================================ networks

def chunked(model, L: int, budget: float):
    """Posterior mean of a network with rows chunked so that one attention map stays below `budget` entries."""
    from markov_score import unet_ddpm as ud
    c = int(max(1, min(512, budget // float(L * L))))
    return lambda X, t: ud.posterior_mean(model, X, t, chunk=c)


def train_net(cfg, ds, k, seed, n, A, val_score, build, lr, tag):
    """E109's continuous-level DSM recipe for any network: t log-uniform in [t_min, t_max], the source's checkpoint
    ladder, the checkpoint with the lowest validation DSM `val_score(pm)` on the twelve levels. Returns (model, info)."""
    import torch
    from markov_score import unet_ddpm as ud
    torch.set_num_threads(int(cfg["torch_threads"]))
    s = int(rng_for(f"e110-{tag}-init", ds, k, seed, n).integers(0, 2**31 - 1))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(s)
        model = build()
    rng = np.random.default_rng(int(rng_for(f"e110-{tag}-train", ds, k, seed, n).integers(0, 2**31 - 1)))
    torch.manual_seed(s + 1)
    opt = torch.optim.Adam(model.parameters(), lr=float(lr))
    ck = set(int(c) for c in cfg["ladders"][ds])
    lo, hi = math.log(cfg["t_min"]), math.log(cfg["t_max"])
    shape_t = (-1,) + (1,) * (A.ndim - 1)
    saved = {}
    model.train()
    t0 = time.time()
    for step in range(1, max(ck) + 1):
        idx = rng.integers(0, len(A), size=min(int(cfg["batch_size"]), len(A)))
        a = torch.as_tensor(A[idx], dtype=torch.float32)
        t = torch.as_tensor(np.exp(rng.uniform(lo, hi, size=len(idx))), dtype=torch.float32)
        al, de = torch.exp(-t).reshape(shape_t), (1.0 - torch.exp(-2.0 * t)).reshape(shape_t)
        z = torch.as_tensor(rng.standard_normal(a.shape), dtype=torch.float32)
        loss = ((model(al * a + torch.sqrt(de) * z, t) - z) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
        opt.step()
        if step in ck:
            saved[step] = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
    train_wall = time.time() - t0
    model.eval()
    pm = lambda X, t: ud.posterior_mean(model, X, t)  # noqa: E731
    curve, best, best_v = {}, None, np.inf
    for step in sorted(saved):
        model.load_state_dict(saved[step])
        v = float(val_score(pm))
        curve[step] = v
        if v < best_v:
            best, best_v = step, v
    model.load_state_dict(saved[best])
    info = dict(checkpoint=best, at_cap=int(best == max(ck)), n_params=int(sum(p.numel() for p in model.parameters())),
                val=best_v, train_wall=train_wall, val_curve=";".join(f"{a}:{b:.6f}" for a, b in sorted(curve.items())))
    return model, info


def transformer_of(cfg, ds, state):
    from markov_score import nn_torch as nt
    m = nt.Transformer(**cfg["tfm"], ch=2, pos="rel") if e109.DIM[ds] == 2 else nt.build("transformer", 32, **cfg["tfm"])
    m.load_state_dict(state)
    m.eval()
    return m


# ============================================================================================ synthetic long bundles

def synth_scorer(cfg, ds, seed):
    """Test DSM at L >= 512 on e93.make_data's test bundle at L with n_test from `n_test_long` (the bundle's tags depend
    on d and seed only, so a 2-chain training set is drawn to build it)."""
    import e93_alpha_scaling as e93
    cache = {}

    def score(pm, L):
        if L not in cache:
            c93 = dict(cfg["e93"], n_test=int(cfg["n_test_long"][L]), n_val=2)
            cache[L] = e93.make_data(c93, ds, L, seed, 2)["test"]
        ex, bay = e93.excess_levels(pm, cache[L])
        return dict(dsm=float(ex.mean() + bay.mean()), excess=float(ex.mean()), bayes=float(bay.mean()))
    return score


def long_transformers(cfg, ds, k, seed, n):
    """Synthetic only: transformers trained on windows of d in `long_tfm`, n 32 / d of them (at least 2)."""
    import e93_alpha_scaling as e93
    from markov_score import nn_torch as nt
    out = {}
    for d in cfg["long_tfm"]:
        m = max(2, (n * 32) // int(d))
        data = e93.make_data(dict(cfg["e93"]), ds, int(d), seed, m)

        def val_score(pm, data=data):
            return float(e93.excess_levels(pm, data["val"])[0].mean())
        model, info = train_net(cfg, ds, k, seed, n, data["A"], val_score,
                                lambda: nt.build("transformer", 32, **cfg["tfm"]), cfg["tfm_lr"], f"tfm{d}")
        out[f"tfm_d{d}"] = (model, {**info, "train_windows": m, "train_d": int(d)})
    return out


# ============================================================================================ one cell

def _cell(args):
    cfg, ds, k, seed, n, out = args
    import torch
    from markov_score import nn_torch as nt
    t_cell = time.time()
    out = Path(out)
    base = dict(dataset=ds, k=k, seed=seed, n=n)
    D = e109.SETUP[ds](cfg, ds, k, seed, n)
    fit = D.pop("fit")
    rows = [{**base, "kind": "fit", "arm": "kernel", "L": 32, **fit}]
    _, state, info = e109.train_transformer(cfg, ds, k, seed, n, D["A"], D["val_score"])
    nets = {"transformer": transformer_of(cfg, ds, state)}
    rows.append({**base, "kind": "fit", "arm": "transformer", "L": 32, **info})
    if e109.DIM[ds] == 1:
        nets["window"], info = train_net(cfg, ds, k, seed, n, D["A"], D["val_score"],
                                         lambda: nt.build("window", 32, **cfg["window"]), cfg["window_lr"], "window")
        rows.append({**base, "kind": "fit", "arm": "window", "L": 32, **info})
    if ds in SYNTH:
        for arm, (model, info) in long_transformers(cfg, ds, k, seed, n).items():
            nets[arm] = model
            rows.append({**base, "kind": "fit", "arm": arm, "L": int(info["train_d"]), **info})
    torch.save({a: m.state_dict() for a, m in nets.items()}, ensure_dir(out / "models") / f"{ds}_k{k}_s{seed}_n{n}.pt")
    long_score = synth_scorer(cfg, ds, seed) if ds in SYNTH else None

    # ---- denoising at every length
    for L in cfg["lengths"]:
        use_own = long_score is not None and L in cfg["n_test_long"]
        t0 = time.time()
        r = long_score(D["kernel_pm"](0), L) if use_own else D["kernel_score"](L)
        rows.append({**base, "kind": "dsm", "arm": "kernel", "L": L, **r, "wall": time.time() - t0})
        for arm, model in nets.items():
            t0 = time.time()
            pm = chunked(model, L, cfg["attn_budget"])
            r = long_score(pm, L) if use_own else D["score"](pm, L)
            rows.append({**base, "kind": "dsm", "arm": arm, "L": L, **r, "wall": time.time() - t0})
        print(f"  [E110] {ds}{k or ''} s={seed} n={n} L={L} dsm " + " ".join(
            f"{x['arm']}={x['dsm']:.4f}" for x in rows if x["kind"] == "dsm" and x["L"] == L), flush=True)

    # ---- generation at every length
    ladder = np.geomspace(cfg["t_max"], cfg["t_min"], int(cfg["gen_steps"]) + 1)
    keep = {}
    ch = e109.DIM[ds]
    for L, m in zip(cfg["lengths"], cfg["n_gen"][ch]):
        shape = (m, L) if ch == 1 else (m, L, 2)
        R = D["reference"](L, m, rng_for("e110-ref", ds, k, seed, n, L))
        if R is None or len(R) == 0:
            continue
        noise = lambda: rng_for("e110-gen-noise", ds, k, seed, n, L)  # noqa: E731  the same for every arm

        def add(arm, G, wall, L=L, R=R):
            r = {**base, "kind": "gen", "arm": arm, "L": L, **e109.gen_metrics(G, R, cfg, seed),
                 **long_metrics(G, R, cfg), "wall": wall, "sec_per_site": wall / max(1, G.shape[0] * G.shape[1])}
            rows.append(r)
            keep[f"{arm}_L{L}"] = G[: int(cfg["n_keep"])]
            print(f"  [E110] {ds}{k or ''} s={seed} n={n} L={L} {arm:12s} pair_sw2={r['pair_sw2']:.4f} "
                  f"dwell_w1={r['dwell_w1']:.3f} acf_long={r['acf_long_err']:.3f} ({wall:.0f}s)", flush=True)

        kpm = D["kernel_pm"](m) if ds != "calcium" else D["kernel_pm"](m, L)
        arms = [("kernel", lambda: e109.generate(kpm, shape, ladder, noise())),
                ("kernel_chain", lambda: e109._first(D["kernel_chain"](noise(), m, L)))]
        arms += [(a, lambda model=model: e109.generate(chunked(model, L, cfg["attn_budget"]), shape, ladder, noise()))
                 for a, model in nets.items()]
        if D["oracle_pm"] is not None:
            arms.append(("oracle", lambda: e109.generate(D["oracle_pm"](m), shape, ladder, noise())))
            arms.append(("exact", lambda: D["exact"](L, m, rng_for("e110-exact2", ds, k, seed, n, L))))
        for arm, fn in arms:
            t0 = time.time()
            add(arm, fn(), time.time() - t0)
        if D["heldout"] is not None:
            try:
                H = D["heldout"](L)
            except (ValueError, IndexError):
                H = None
            if H is not None and len(H) > 0:
                add("heldout", H, 0.0)
        keep[f"reference_L{L}"] = R[: int(cfg["n_keep"])]
    if seed == int(cfg["image_seed"]):
        np.savez_compressed(ensure_dir(out / "samples") / f"{ds}_k{k}_s{seed}_n{n}.npz", **keep,
                            **{f"meta_{a}": np.asarray(b) for a, b in D["meta"].items()})
    for r in rows:
        r["cell_wall"] = time.time() - t_cell
    print(f"  [E110] {ds}{k or ''} seed={seed} n={n} done in {time.time() - t_cell:.0f} s", flush=True)
    return rows


def _cells(cfg, out):
    cells = []
    for ds in cfg["datasets"]:
        ks = tuple(cfg["calcium_sets"]) if ds == "calcium" else (0,)
        for n in sorted(cfg["sizes"][ds], reverse=True):                 # the slow fits first
            for k in ks:
                for s in cfg["seeds"][ds]:
                    cells.append((cfg, ds, int(k), int(s), int(n), str(out)))
    return cells


def part_all(cfg, out, workers):
    rows = run_cells(_cells(cfg, out), _cell, workers, out, "e110.csv", key=lambda c: f"{c[1]}_k{c[2]}_s{c[3]}_n{c[4]}")
    write_csv(Path(out) / "e110.csv", rows)


def main() -> None:
    parser = experiment_parser("e110_long_sequences", "long sequences: length transfer of denoising and generation")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    parts = {"all": ("fits, dsm and generation at every length", lambda c, o: part_all(c, o, args.workers))}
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
