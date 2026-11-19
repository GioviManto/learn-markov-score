"""Shared helpers of the readers of E83-E87 (Jerome's review experiments, registered 19 Nov 2026).

A FAILED or missing fit counts AGAINST every prediction it enters: a seed mean needs every registered seed finite, a
paired win needs both rows finite, and a count of wins is over the registered seeds.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def csvs(*patterns, required=True):
    paths = sorted(p for pattern in patterns for p in glob.glob(str(ROOT / pattern)))
    if not paths:
        if required:
            raise SystemExit(f"no files match {patterns}")
        return None
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)


def one_per_fit(d, keys, risk="risk_pooled"):
    """One row per fit (the per-level rows collapsed), failed fits as NaN risk."""
    d = d.drop_duplicates(list(keys)).copy()
    d["risk"] = d[risk]
    if "failed" in d:
        d.loc[d.failed.fillna(0).astype(int) == 1, "risk"] = np.nan
    return d


def seed_values(d, seeds, **where):
    """The risks of the registered seeds for one condition (NaN where missing)."""
    m = np.ones(len(d), bool)
    for k, v in where.items():
        m &= (d[k] == v).to_numpy() if not isinstance(v, float) else np.isclose(d[k].astype(float), v)
    s = d[m].set_index("seed").risk
    return np.array([s.get(i, np.nan) for i in seeds], dtype=float)


def seed_mean(v):
    return float(np.mean(v)) if np.all(np.isfinite(v)) else float("nan")


def wins(a, b):
    """Seeds where a < b, both finite (a missing row is a loss)."""
    return int(np.sum(np.isfinite(a) & np.isfinite(b) & (a < b)))


def verdict(name, ok, detail):
    print(f"  {name}: {'CONFIRMED' if ok else 'FALSIFIED'}  {detail}")
    return bool(ok)
