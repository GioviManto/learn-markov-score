#!/usr/bin/env python
"""Read E115 (the MDN kernel with C chosen on validation data) exactly as registered (E115.json).

Written on 12 Dec 2026 before any E115 output existed. Inputs:
    outputs/hpc_E115_laplace/laplace.csv, outputs/hpc_E115_hairpin/hairpin.csv, outputs/hpc_E115_calcium/calcium.csv
    outputs/hpc_E30_s*/joint.csv (G1), outputs/hpc_E56_s*/kernels.csv (P2), outputs/hpc_E98_kern/kernels.csv (G1b, P4),
    outputs/hpc_E96_kern_b/kernels.csv (G1b, P5)

    PYTHONPATH=src python tools/core/read_e115.py          # prints G1, G1b, G2, P1-P5, D1, D2

C is chosen per (dataset, seed, n) as the MDN arm with the lowest validation loss at its chosen checkpoint (Laplace:
val_risk; real data: the minimum of val_curve), ties to the smaller C; a failed cell cannot be chosen. Seed-paired
counts: a seed whose chosen MDN or comparison row is missing or failed counts against the prediction.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
COMPONENTS = (1, 2, 4, 8, 16)
LAPLACE = dict(seeds=tuple(range(16)), sizes=(32, 128, 512, 2048))
HAIRPIN = dict(seeds=tuple(range(8)), sizes=(16, 64, 256))
CALCIUM = dict(dataset=7, seeds=(0, 1, 2, 3), sizes=(16, 128, 512))
REPRO = (0, 16)


def _read(pattern, root=ROOT):
    fs = sorted(glob.glob(str(root / "outputs" / pattern)))
    return pd.concat([pd.read_csv(f, low_memory=False) for f in fs], ignore_index=True) if fs else None


def val_best(curve) -> float:
    """Lowest finite value of a 'it:value;it:value' validation curve (inf if none)."""
    if not isinstance(curve, str) or not curve:
        return np.inf
    v = [float(x.split(":")[1]) for x in curve.split(";") if ":" in x]
    v = [x for x in v if np.isfinite(x)]
    return min(v) if v else np.inf


def laplace_cells(d: pd.DataFrame) -> pd.DataFrame:
    """One row per (seed, n, arm): components, val (validation risk), risk_pooled, kernel_hellinger."""
    c = d.drop_duplicates(["seed", "n_chains", "arm"]).rename(columns={"n_chains": "n", "val_risk": "val"})
    return c[["seed", "n", "arm", "components", "val", "risk_pooled", "kernel_hellinger"]].reset_index(drop=True)


def real_cells(d: pd.DataFrame) -> pd.DataFrame:
    """One row per (seed, n, arm) of E98/E88-format rows: components, val (best of val_curve), test (dsm, level -1)."""
    d = d.copy()
    if "components" not in d.columns:                 # E98/E96's own rows
        d["components"] = -1
    failed = pd.to_numeric(d.get("failed", 0), errors="coerce").fillna(0).astype(int)
    d["failed"] = failed
    sel = (d.metric == "dsm") & (d.level == -1)
    if "neuron" in d.columns:
        sel &= d.neuron == -1
    ok = d[sel & (d.failed == 0)].copy()
    ok["val"] = ok.val_curve.map(val_best)
    ok = ok.rename(columns={"n_req": "n", "value": "test"})
    return ok[["seed", "n", "arm", "components", "val", "test"]].drop_duplicates(["seed", "n", "arm"]).reset_index(
        drop=True)


def choose(cells: pd.DataFrame) -> pd.DataFrame:
    """The chosen MDN per (seed, n): lowest finite val, ties to the smaller C."""
    m = cells[cells.arm.str.match(r"^mdn\d+$") & np.isfinite(cells.val)]
    m = m.sort_values(["seed", "n", "val", "components"])
    return m.drop_duplicates(["seed", "n"], keep="first").reset_index(drop=True)


def paired_below(a: pd.Series, b: pd.Series, seeds) -> int:
    """Seeds where a < b strictly; a seed missing from either side counts against."""
    return int(sum(1 for s in seeds if s in a.index and s in b.index and np.isfinite(a[s]) and np.isfinite(b[s])
                   and a[s] < b[s]))


# ---------------------------------------------------------------------------------------------------- gates

def g1(lap: pd.DataFrame | None, e30: pd.DataFrame | None) -> tuple[bool, str]:
    if lap is None or e30 is None:
        return False, "G1 FAIL (cannot verify: E115 laplace or E30 outputs missing)"
    mine = lap[lap.arm == "mdn4"]
    ref = e30[e30.arm == "mdn"].drop_duplicates(["seed", "n_chains", "t"])
    j = mine.merge(ref[["seed", "n_chains", "t", "sq_ref", "risk_pooled"]], on=["seed", "n_chains", "t"],
                   suffixes=("", "_e30"))
    if j.empty:
        return False, "G1 FAIL (no overlapping rows with E30's mdn)"
    d_ref = float(((j.sq_ref - j.sq_ref_e30).abs() / j.sq_ref_e30.abs()).max())
    c = j.drop_duplicates(["seed", "n_chains"])
    rel = (c.risk_pooled - c.risk_pooled_e30).abs() / c.risk_pooled_e30.abs()
    n_total = len(LAPLACE["seeds"]) * len(LAPLACE["sizes"])
    frac = float((rel <= 0.02).sum()) / n_total
    ok = bool(d_ref <= 1e-12 and frac >= 0.9)
    return ok, (f"G1 {'PASS' if ok else 'FAIL'}: C=4 sq_ref max rel diff vs E30 {d_ref:.2e}; pooled risk within 2% "
                f"in {frac:.1%} of {n_total} cells (median rel diff {rel.median():.2e})")


def _repro_value(d: pd.DataFrame | None, arm: str, seed: int, n: int, dataset: int | None = None) -> float:
    if d is None:
        return np.nan
    sel = (d.arm == arm) & (d.seed == seed) & (d.n_req == n) & (d.metric == "dsm") & (d.level == -1)
    if "neuron" in d.columns:
        sel &= d.neuron == -1
    if dataset is not None and "dataset" in d.columns:
        sel &= d.dataset == dataset
    v = d[sel].value
    return float(v.iloc[0]) if len(v) else np.nan


def g1b(hp, e98, ca, e96) -> tuple[bool, str]:
    s, n = REPRO
    msgs, ok = [], True
    for name, mine, ref, k in (("hairpin", hp, e98, None), ("calcium", ca, e96, CALCIUM["dataset"])):
        a, b = _repro_value(mine, "free4", s, n, k), _repro_value(ref, "free4", s, n, k)
        rel = abs(a - b) / abs(b) if np.isfinite(a) and np.isfinite(b) else np.inf
        ok &= bool(rel <= 1e-6)
        msgs.append(f"{name} free4 {a:.6g} vs {b:.6g} (rel {rel:.1e})")
    return ok, f"G1b {'PASS' if ok else 'FAIL'}: " + "; ".join(msgs)


def g2(lap, hp, ca) -> tuple[bool, str]:
    parts, ok = [], True
    for name, d, spec, key in (("laplace", lap, LAPLACE, "n_chains"), ("hairpin", hp, HAIRPIN, "n_req"),
                               ("calcium", ca, CALCIUM, "n_req")):
        want = {(s, n, f"mdn{c}") for s in spec["seeds"] for n in spec["sizes"] for c in COMPONENTS}
        have = set() if d is None else {(int(r.seed), int(getattr(r, key)), r.arm) for r in
                                        d.drop_duplicates(["seed", key, "arm"]).itertuples()}
        cells = None if d is None else (laplace_cells(d) if name == "laplace" else real_cells(d))
        chosen = 0 if cells is None else len(choose(cells))
        n_groups = len(spec["seeds"]) * len(spec["sizes"])
        good = want <= have and chosen == n_groups
        ok &= good
        parts.append(f"{name} {len(want & have)}/{len(want)} cells, a chosen C in {chosen}/{n_groups}")
    return ok, f"G2 {'PASS' if ok else 'FAIL'}: " + "; ".join(parts)


# ---------------------------------------------------------------------------------------------- predictions

def predictions(lap, e56, hp, e98, ca, e96) -> list[tuple[str, bool, str]]:
    out = []
    lc = laplace_cells(lap) if lap is not None else None
    ch = choose(lc) if lc is not None else pd.DataFrame(columns=["seed", "n", "components", "kernel_hellinger"])
    medc = {n: float(ch[ch.n == n].components.median()) if (ch.n == n).any() else np.nan for n in (32, 2048)}
    out.append(("P1", bool(medc[2048] > medc[32]), f"median chosen C: n 32 -> {medc[32]}, n 2048 -> {medc[2048]}"))

    nk = None if e56 is None else e56[(e56.arm == "energy") & (pd.to_numeric(e56.get("failed", 0)).fillna(0) == 0)]
    wins = {}
    for n in (512, 2048):
        a = pd.Series(dtype=float) if nk is None else nk[nk.n_chains == n].drop_duplicates("seed").set_index(
            "seed").kernel_hellinger
        b = ch[ch.n == n].set_index("seed").kernel_hellinger
        wins[n] = paired_below(a, b, LAPLACE["seeds"])
    out.append(("P2", all(v >= 12 for v in wins.values()),
                f"neural kernel closer than the chosen MDN in {wins[512]}/16 (n 512), {wins[2048]}/16 (n 2048) seeds"))

    c4 = lc[(lc.arm == "mdn4") & (lc.n == 2048)].kernel_hellinger.median() if lc is not None else np.nan
    cs = ch[ch.n == 2048].kernel_hellinger.median() if len(ch) else np.nan
    r = float(cs / c4) if np.isfinite(c4) and c4 > 0 else np.nan
    out.append(("P3", bool(r >= 0.8), f"chosen-MDN / C=4 median kernel error at n 2048 = {r:.3f}"))

    for pid, mine, ref, spec, need in (("P4", hp, e98, HAIRPIN, 5), ("P5", ca, e96, CALCIUM, 3)):
        if mine is None or ref is None:
            out.append((pid, False, "outputs missing"))
            continue
        r_ = ref
        if "dataset" in r_.columns and pid == "P5":
            r_ = r_[r_.dataset == CALCIUM["dataset"]]
        e = real_cells(r_[r_.arm == "energy"])
        cm = choose(real_cells(mine))
        counts = {}
        for n in spec["sizes"]:
            a = e[e.n == n].set_index("seed").test
            b = cm[cm.n == n].set_index("seed").test
            counts[n] = paired_below(a, b, spec["seeds"])
        k = len(spec["seeds"])
        out.append((pid, all(v >= need for v in counts.values()),
                    "energy below the chosen MDN in " + ", ".join(f"{v}/{k} (n {n})" for n, v in counts.items())))
    return out


def main() -> int:
    lap = _read("hpc_E115_laplace/laplace.csv")
    hp = _read("hpc_E115_hairpin/hairpin.csv")
    ca = _read("hpc_E115_calcium/calcium.csv")
    e30 = _read("hpc_E30_s*/joint.csv")
    e56 = _read("hpc_E56_s*/kernels.csv")
    e98 = _read("hpc_E98_kern/kernels.csv")
    e96 = _read("hpc_E96_kern_b/kernels.csv")
    for ok, msg in (g1(lap, e30), g1b(hp, e98, ca, e96), g2(lap, hp, ca)):
        print(msg)
    for pid, ok, msg in predictions(lap, e56, hp, e98, ca, e96):
        print(f"{pid} {'CONFIRMED' if ok else 'FALSIFIED'}: {msg}")
    for name, d, conv in (("laplace", lap, laplace_cells), ("hairpin", hp, real_cells), ("calcium", ca, real_cells)):
        if d is None:
            continue
        c = conv(d)
        print(f"\nD1 {name}: chosen C counts per n")
        print(choose(c).groupby("n").components.value_counts().unstack(fill_value=0).to_string())
        col = "kernel_hellinger" if name == "laplace" else "test"
        print(f"D2 {name}: median {col} per (C, n)")
        print(c[c.arm.str.match(r"^mdn\d+$")].pivot_table(index="components", columns="n", values=col,
                                                         aggfunc="median").round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
