#!/usr/bin/env python
"""E123 — scarce real data from a first-order chain: single-molecule FRET of yeast Hsp90 (registry E123.json).

Each molecule gives a short trace before photobleaching; the FRET efficiency hops between an open and a closed
conformation and is seen through camera and shot noise. E98's model (a first-order chain plus white noise) and E98's cells
(imported, unchanged) apply: only the data change. The module patches E98's four data functions (load, train_pool,
blocks, sig) so that windows never straddle two molecules; the cells are wrapped here so that worker processes import
this module, and the patch, before they run.

Parts: check (G1) -> check.csv; ref -> ref.csv; kernels -> kernels.csv; nets -> nets.csv (E98's formats).

The data are NOT in git: MSD_SMFRET_DIR (or --set data_dir=...) points at the folder with the Zenodo 7273266 zip.

    python experiments/e123_smfret.py --quick --output-dir outputs/E123_quick --workers 4
"""
from __future__ import annotations

import hashlib
import os
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e98_hairpin as e98  # noqa: E402
from common import apply_overrides, experiment_parser, provenance, run_cells, select_parts  # noqa: E402
from markov_score.utils import ensure_dir, rng_for, write_csv, write_json  # noqa: E402

ZIP = "yHsp90_AMP-PNP_trace_files.zip"
SHA256 = "1611ea25eef56a71b6bc01613f7cf137aa188ae6c112e5cbe429505a715c1122"
DEFAULT_DIR = os.environ.get("MSD_SMFRET_DIR", str(Path.home() / "msd-icml" / "data" / "zenodo-7273266-hsp90-smfret"))
D = e98.D_SITES

SETTINGS = dict(e98.SETTINGS, data_dir=DEFAULT_DIR, seeds=(0, 1, 2, 3), sizes=(256, 64, 16),
                nets=("mlp", "window", "transformer"), frac_train=0.6, frac_val=0.15, acc_min=40.0, acc_drop=0.3,
                acc_smooth=10, acc_back=10, tot_drop=0.4, blink_run=5, e_clip=(-0.25, 1.25), min_len=32,
                n_traces=58, n_molecules=53, n_frames=9918, sigma2_range=(0.2, 0.9))
QUICK = dict(e98.QUICK, seeds=(0,), sizes=(16,))


# ----------------------------------------------------------------------------------------------- data

def _parse(raw: bytes) -> np.ndarray:
    lines = raw.decode("latin1").replace("\r\n", "\n").replace("\r", "\n").strip().split("\n")
    return np.array([[float(v) for v in ln.split("\t")] for ln in lines[1:] if ln.strip()])


def traces(cfg) -> tuple[list[np.ndarray], str]:
    """The 58 traces (r_r, o_g, r_g) in the order T0, T1, ... and the zip's sha256."""
    path = Path(cfg["data_dir"]) / ZIP
    raw = path.read_bytes()
    with zipfile.ZipFile(path) as z:
        names = sorted((n for n in z.namelist() if n.endswith(".dat")),
                       key=lambda n: int(Path(n).stem.lstrip("T")))
        return [_parse(z.read(n)) for n in names], hashlib.sha256(raw).hexdigest()


def crop(a: np.ndarray, cfg) -> np.ndarray | None:
    """FRET efficiency of one molecule up to acceptor bleaching and the first donor blink (registry E123.json)."""
    rr, dd, da = a[:, 0], a[:, 1], a[:, 2]
    r0 = float(np.median(rr[:20]))
    if r0 < cfg["acc_min"]:
        return None
    k = int(cfg["acc_smooth"])
    low = np.convolve(rr, np.ones(k) / k, "same") < cfg["acc_drop"] * r0
    end = max(0, (int(np.argmax(low)) if low.any() else len(a)) - int(cfg["acc_back"]))
    if end < int(cfg["min_len"]):
        return None
    tot = (dd + da)[:end]
    bad = np.convolve(~(tot > cfg["tot_drop"] * np.median(tot)), np.ones(int(cfg["blink_run"])), "same") >= int(cfg["blink_run"])
    end = int(np.argmax(bad)) if bad.any() else end
    if end < int(cfg["min_len"]):
        return None
    lo, hi = cfg["e_clip"]
    return np.clip(da[:end] / (da[:end] + dd[:end]), lo, hi)


def pooled_sigma(segs) -> float:
    """E88's estimator on autocovariances pooled over molecules, each centred: sigma^2 = C0 - C1^2 / C2."""
    C, N = np.zeros(3), np.zeros(3)
    for s in segs:
        x = s - s.mean()
        for k in range(3):
            C[k] += float(np.sum(x[k:] * x[: len(x) - k]))
            N[k] += len(x) - k
    c0, c1, c2 = C / N
    return float(np.sqrt(max(c0 - c1 * c1 / c2, 0.0))) if c2 > 0 else float("nan")


_CACHE: dict = {}


def load(cfg) -> dict:
    key = (cfg["data_dir"], float(cfg["frac_train"]), float(cfg["frac_val"]), float(cfg["half_width"]))
    if key in _CACHE:
        return _CACHE[key]
    tr, sha = traces(cfg)
    segs = [s for s in (crop(a, cfg) for a in tr) if s is not None]
    perm = rng_for("e123-molecule-split").permutation(len(segs))
    a = int(round(cfg["frac_train"] * len(segs)))
    b = a + int(round(cfg["frac_val"] * len(segs)))
    part = {"train": [segs[i] for i in perm[:a]], "val": [segs[i] for i in perm[a:b]], "test": [segs[i] for i in perm[b:]]}
    x = np.concatenate(part["train"])
    m, s = float(x.mean()), float(x.std())
    c = e98.clip_level(cfg)
    z = {k: [np.clip((v - m) / s, -c, c) for v in vs] for k, vs in part.items()}
    out = dict(**z, sigma=pooled_sigma(z["train"]), sha=sha, n_traces=len(tr), n_molecules=len(segs),
               n_frames=int(sum(len(v) for v in segs)), mean_E=m, sd_E=s,
               split=";".join(f"{k}:{len(v)}" for k, v in part.items()))
    _CACHE[key] = out
    return out


def train_pool(cfg, data) -> np.ndarray:
    st = int(cfg["stride"])
    return np.stack([z[i: i + D] for z in data["train"] for i in range(0, len(z) - D + 1, st)])


def blocks(zs) -> np.ndarray:
    if isinstance(zs, np.ndarray):
        zs = [zs]
    return np.concatenate([z[: (len(z) // D) * D].reshape(-1, D) for z in zs if len(z) >= D])


def sig(data, W) -> np.ndarray:
    return np.full(len(W), data["sigma"])


def _patch():
    e98.load, e98.train_pool, e98.blocks, e98.sig = load, train_pool, blocks, sig


_patch()                                          # at import: worker processes import this module before a cell runs


def _kcell(args):
    return e98._kernel_cell(args)


def _ncell(args):
    return e98._net_cell(args)


def _rcell(args):
    return e98._ref_cell(args)


# ------------------------------------------------------------------------------------------- parts

def part_check(cfg, out, workers=1):
    data = load(cfg)
    s2 = data["sigma"] ** 2
    lo, hi = cfg["sigma2_range"]
    row = dict(gate="G1", sha256=data["sha"], sha_ok=int(data["sha"] == SHA256), n_traces=data["n_traces"],
               n_molecules=data["n_molecules"], n_frames=data["n_frames"],
               counts_ok=int(data["n_traces"] == cfg["n_traces"] and data["n_molecules"] == cfg["n_molecules"]
                             and data["n_frames"] == cfg["n_frames"]),
               sigma2=s2, sigma_ok=int(lo <= s2 <= hi), mean_E=data["mean_E"], sd_E=data["sd_E"], split=data["split"],
               pool=len(train_pool(cfg, data)), n_val=len(blocks(data["val"])), n_test=len(blocks(data["test"])))
    row["ok"] = int(row["sha_ok"] and row["counts_ok"] and row["sigma_ok"])
    write_csv(Path(out) / "check.csv", [row])
    print(row)


def part_ref(cfg, out, workers):
    cells = [(cfg, s) for s in cfg["seeds"]]
    write_csv(Path(out) / "ref.csv", run_cells(cells, _rcell, workers, out, "ref.csv", key=lambda c: f"s{c[1]}"))


def part_kernels(cfg, out, workers):
    cells = [(cfg, s, n, a) for n in sorted(cfg["sizes"], reverse=True) for a in cfg["arms"] for s in cfg["seeds"]]
    write_csv(Path(out) / "kernels.csv", run_cells(cells, _kcell, workers, out, "kernels.csv",
                                                   key=lambda c: f"s{c[1]}_n{c[2]}_{c[3]}"))


def part_nets(cfg, out, workers):
    cells = [(cfg, s, n, a) for n in sorted(cfg["sizes"], reverse=True) for a in cfg["nets"] for s in cfg["seeds"]]
    write_csv(Path(out) / "nets.csv", run_cells(cells, _ncell, workers, out, "nets.csv",
                                                key=lambda c: f"s{c[1]}_n{c[2]}_{c[3]}"))


def main() -> None:
    parser = experiment_parser("e123_smfret", "scarce real first-order data: single-molecule FRET of Hsp90")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = dict(SETTINGS)
    if args.quick:
        cfg.update(QUICK)
    cfg = apply_overrides(cfg, args.set)
    w = args.workers
    parts = {"check": ("G1 data", lambda c, o: part_check(c, o, w)),
             "ref": ("lmmse reference", lambda c, o: part_ref(c, o, w)),
             "kernels": ("kernels by EM through BP", lambda c, o: part_kernels(c, o, w)),
             "nets": ("networks by DSM", lambda c, o: part_nets(c, o, w))}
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
