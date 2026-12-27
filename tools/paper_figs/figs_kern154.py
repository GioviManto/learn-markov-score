"""E153's alanine kernels and E154's kernel curves and samples, for the figures of figs_v8.

alanine      the test loss of E153's kernel with the lowest validation loss over the training budgets
loss         E154's loss at 32 to 2,048 sites (E110's rows with the new kernels)
sequences    E154's 512-site sequences (E130's and E126's)
gaps         E154's CRPS and samples of kernel_cond (E112's)
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from figs_v6 import q

BIG = {"laplace": 2048, "field": 2048, "hairpin": 256, "calcium": 512, "alanine": 4096}


def root(ctx) -> Path:
    return Path(os.environ.get("MSD_V8_ROOT", ctx.REPO / "outputs"))


def alanine(ctx) -> dict:
    """n -> (median, quartiles) of the DSM loss on 32 frames."""
    d = pd.read_csv(root(ctx) / "hpc_E153" / "fits.csv", low_memory=False)
    d = d[d.failed == 0]
    c = d.loc[d.groupby(["n", "seed"]).val.idxmin()]
    assert (c.groupby("n").seed.nunique() == 8).all() and c.n.nunique() == 5
    return {int(n): q(v.dsm_32.values) for n, v in c.groupby("n")}


def loss(ctx) -> pd.DataFrame:
    return pd.read_csv(root(ctx) / "hpc_E154" / "dsm.csv", low_memory=False)


def gaps(ctx) -> pd.DataFrame:
    d = pd.read_csv(root(ctx) / "hpc_E154" / "cond.csv", low_memory=False)
    return d[d.arm == "kernel_cond"]


def npz(ctx, part: str, ds: str, seed: int = 0):
    f = list((root(ctx) / "hpc_E154" / f"{part}_samples").glob(f"{ds}_k*_s{seed}_n{BIG[ds]}.npz"))
    assert len(f) == 1, (part, ds, seed, f)
    return np.load(f[0])


def sequences(ctx, ds: str, seed: int, reference) -> np.ndarray:
    """The kernel's sequences, after checking that they were drawn next to the same data."""
    z = npz(ctx, "gen", ds, seed)
    assert np.allclose(z["reference"], reference), (ds, seed)
    return z["kernel"]
