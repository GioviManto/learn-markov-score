#!/usr/bin/env python
"""E127 — the predeclared read (experiments/registry/E127.json): gates G1-G3, predictions P1-P4, D1-D2.

Inputs (frozen): outputs/hpc_E127_h{035,040,045,055,065}/arms.csv (one job per H), outputs/hpc_E127_check/arms.csv
(H = 0.6, seed 0, gate G1); E83's outputs/hpc_E83_h*/arms.csv, E108's outputs/hpc_E108/arms.csv and E89's
outputs/E89/dsm.csv for the comparison rows.

Writes outputs/E127_dsm/dsm.csv with E89's formula and columns (source E127, cell fgn, family = H), so Figure 5 can draw
E83 (via E89), E108 and E127 together. Exit status 1 if any gate fails (or a file is missing), else 0; the predictions
are verdicts, printed, and do not set the exit status.

    PYTHONPATH=src python tools/core/read_e127.py [--outputs DIR]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "core"))
sys.path.insert(0, str(ROOT / "experiments"))
import e89_dsm_rescore as e89  # noqa: E402

N = 2048
HURST = (0.35, 0.4, 0.45, 0.55, 0.65)
DIRS = {H: f"hpc_E127_h{round(H * 100):03d}" for H in HURST}
CHECK = "hpc_E127_check"
SEEDS = tuple(range(8))
ARMS = ("pair", "first", "transformer", "window", "mlp", "floor1", "floor2")
MODELS = ("first", "pair", "window", "mlp", "transformer")


def dsm(rows: pd.DataFrame, source: str) -> pd.DataFrame:
    """E89's DSM table for E83-format rows (failed rows dropped here; they count against in the predictions)."""
    ok = rows[rows.failed.fillna(0) == 0]
    return e89.dsm_table(e89._per_level(ok, source, cell="fgn", family_col="hurst"))


def excess(table: pd.DataFrame, arm: str) -> pd.Series:
    d = table[(table.arm == arm) & (table.n_chains == N)].copy()
    d["hurst"] = d.family.astype(float).round(4)
    return d.set_index(["hurst", "seed"]).excess


def below(a: pd.Series, b: pd.Series, H: float) -> int:
    """Seeds where a < b at H; a missing or failed cell of a counts against."""
    return sum(1 for s in SEEDS if (H, s) in a.index and (H, s) in b.index and a[(H, s)] < b[(H, s)])


def gate_g1(check: pd.DataFrame, e83: pd.DataFrame, e108: pd.DataFrame) -> tuple[bool, str]:
    """The check cells (H = 0.6, seed 0) have E83's bundles and E83's / E108's pooled risk within 1e-6 relative."""
    msgs, ok = [], True
    ref = pd.concat([e83[e83.arm.isin(["first", "window", "mlp"])], e108], ignore_index=True)
    ref = ref[(np.isclose(ref.hurst, 0.6)) & (ref.seed == 0) & (ref.n_chains == N)].drop_duplicates(["arm"])
    got = check[(np.isclose(check.hurst, 0.6)) & (check.seed == 0) & (check.n_chains == N)].drop_duplicates(["arm"])
    for arm in ("first", "window", "mlp", "transformer"):
        r, g = ref[ref.arm == arm], got[got.arm == arm]
        if len(r) != 1 or len(g) != 1 or int(g.failed.fillna(0).iloc[0]):
            ok = False
            msgs.append(f"{arm}: missing or failed")
            continue
        same = (g.val_bundle.iloc[0] == r.val_bundle.iloc[0]) and (g.test_bundle.iloc[0] == r.test_bundle.iloc[0])
        rel = abs(float(g.risk_pooled.iloc[0]) - float(r.risk_pooled.iloc[0])) / abs(float(r.risk_pooled.iloc[0]))
        ok &= bool(same and rel <= 1e-6)
        msgs.append(f"{arm}: bundles {'same' if same else 'DIFFER'}, risk rel diff {rel:.1e}")
    return ok, "; ".join(msgs)


def gate_g2(e83: pd.DataFrame, e89t: pd.DataFrame) -> tuple[bool, str]:
    mine = excess(dsm(e83, "E83"), "window")
    theirs = excess(e89t[(e89t.source == "E83") & (e89t.cell == "fgn")], "window")
    j = pd.concat([mine.rename("mine"), theirs.rename("e89")], axis=1).dropna()
    rel = float((abs(j.mine - j.e89) / j.e89).max()) if len(j) else np.inf
    ok = len(j) == 6 * len(SEEDS) and rel < 1e-12
    return ok, f"{len(j)} fits, worst relative difference {rel:.1e}"


def gate_g3(new: pd.DataFrame) -> tuple[bool, str, int]:
    """Floors match their closed forms within 2% at every new H, and every (H, seed, arm) cell has a row."""
    cells = new.drop_duplicates(["hurst", "seed", "arm"])
    have = {(round(float(h), 4), int(s), a) for h, s, a in zip(cells.hurst, cells.seed, cells.arm)}
    want = {(H, s, a) for H in HURST for s in SEEDS for a in ARMS}
    missing = sorted(want - have)
    fl = cells[cells.arm.isin(["floor1", "floor2"])]
    rel = (abs(fl.risk_pooled - fl.closed_form) / fl.closed_form) if len(fl) else pd.Series([np.inf])
    n_failed = int(cells.failed.fillna(0).astype(int).sum())
    ok = not missing and len(fl) == 2 * len(HURST) * len(SEEDS) and float(rel.max()) <= 0.02
    return ok, (f"{len(want) - len(missing)}/{len(want)} cells present ({n_failed} failed), "
                f"floors worst relative gap to the closed form {float(rel.max()):.2%}"
                + (f"; first missing {missing[:3]}" if missing else "")), n_failed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    args = ap.parse_args(argv)
    out = Path(args.outputs)

    def read(*parts):
        fs = [out / p / "arms.csv" for p in parts]
        miss = [str(f) for f in fs if not f.is_file()]
        if miss:
            raise FileNotFoundError(", ".join(miss))
        return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)

    try:
        new = read(*DIRS.values())
        new = new[new.n_chains == N]
        check = read(CHECK)
        e83 = pd.concat([pd.read_csv(f) for f in sorted(out.glob("hpc_E83_h*/arms.csv"))], ignore_index=True)
        e83 = e83[e83.n_chains == N]
        e108 = pd.read_csv(out / "hpc_E108" / "arms.csv")
        e89t = pd.read_csv(out / "E89" / "dsm.csv")
    except (FileNotFoundError, ValueError) as exc:
        print(f"E127 inputs missing: {exc}")
        return 1

    g1, m1 = gate_g1(check, e83, e108)
    g2, m2 = gate_g2(e83, e89t)
    g3, m3, _ = gate_g3(new)
    print(f"G1 same pipeline as E83/E108 at H = 0.6, seed 0: {m1} -> {'PASS' if g1 else 'FAIL'}")
    print(f"G2 E89's DSM reproduced on E83's window rows: {m2} -> {'PASS' if g2 else 'FAIL'}")
    print(f"G3 floors and coverage: {m3} -> {'PASS' if g3 else 'FAIL'}")

    table = dsm(new, "E127")
    dest = out / "E127_dsm"
    dest.mkdir(parents=True, exist_ok=True)
    table.to_csv(dest / "dsm.csv", index=False)
    print(f"wrote {dest / 'dsm.csv'}: {len(table)} fits")

    ex = {a: excess(table, a) for a in ARMS}
    nets = ("window", "transformer", "mlp")
    p1 = {H: {a: below(ex["first"], ex[a], H) for a in nets} for H in (0.45, 0.55)}
    ok1 = all(v >= 7 for d in p1.values() for v in d.values())
    print(f"P1 first-order kernel below each network, seeds per H: {p1} -> {'CONFIRMED' if ok1 else 'FALSIFIED'}")

    f1 = ex["floor1"].groupby(level=0).median()
    r2 = {H: float(ex['first'].xs(H, level=0).median() / f1[H]) if H in f1.index else np.nan for H in HURST}
    ok2 = all(0.95 <= r2[H] <= (1.6 if H in (0.45, 0.55) else 1.35) for H in HURST)
    print(f"P2 first-order kernel over floor1 (seed medians): "
          + ", ".join(f"H={H} {v:.2f}" for H, v in r2.items()) + f" -> {'CONFIRMED' if ok2 else 'FALSIFIED'}")

    p3 = {H: below(ex["pair"], ex["first"], H) for H in HURST}
    ok3 = all(p3[H] >= (6 if H in (0.45, 0.55) else 7) for H in HURST)
    print(f"P3 pair below first, seeds per H: {p3} -> {'CONFIRMED' if ok3 else 'FALSIFIED'}")

    med = pd.DataFrame({a: ex[a].groupby(level=0).median() for a in MODELS})
    best = {H: med.loc[H].idxmin() if H in med.index else None for H in HURST}
    net_beats_pair = {H: bool(H in med.index and min(med.loc[H, "window"], med.loc[H, "transformer"]) < med.loc[H, "pair"])
                      for H in (0.35, 0.65)}
    ok4 = all(best[H] == "pair" for H in (0.4, 0.45, 0.55)) and all(net_beats_pair.values())
    print(f"P4 lowest seed median per H: {best}; a network below the pair kernel at 0.35/0.65: {net_beats_pair} -> "
          f"{'CONFIRMED' if ok4 else 'FALSIFIED'}")

    q = pd.DataFrame({f"{a}_{k}": ex[a].groupby(level=0).quantile(p) for a in MODELS
                      for k, p in (("q10", 0.1), ("med", 0.5), ("q90", 0.9))})
    print("\nD1 DSM excess over 8 seeds at the new H (10%, median, 90%):")
    print(q.to_string(float_format=lambda v: f"{v:.2e}"))
    f2 = ex["floor2"].groupby(level=0).median()
    print("\nD2 kernel over its floor (seed medians): "
          + ", ".join(f"H={H}: first {r2[H]:.2f}, pair {float(ex['pair'].xs(H, level=0).median() / f2[H]):.2f}"
                      for H in HURST if H in f2.index))
    return 0 if (g1 and g2 and g3) else 1


if __name__ == "__main__":
    sys.exit(main())
