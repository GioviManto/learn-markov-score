#!/usr/bin/env python
"""E106: build phase_tracks.npz (the colloid's phase along the periodic axis) from Zenodo 14931759.

Input: tr.mat of measurement 043 in 1000mW_3_1kBT.7z (columns x px, y px, frame, particle id; 25 Hz). Extract it first
(7-Zip or py7zr). The archive's md5 (Zenodo: cd35aa6a8295b15931592fc9a6906d06) is checked when --archive is given.

The fringe normal and period are found by maximising |<exp(2 pi i u / L)>| over u = cos(phi) x + sin(phi) y on a fixed
random subsample of 40,000 rows (seed 0): a scan of L in [15.5, 19.5] px at phi = 0, then three alternating refinements
of phi in [-0.03, 0.03] and of L within +-0.05 px. The phase u mod L is cut at the least populated of 68 phase bins (the
barrier) and centred, so the well sits at 0. The first 30,000 frames of every particle are kept (rows sorted by
particle, then frame). Registered as E106's colloid input (experiments/registry/E106.json).
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import scipy.io as sio

ARCHIVE_MD5 = "cd35aa6a8295b15931592fc9a6906d06"


def amp(x, y, sub, L, th):
    k = 2 * np.pi / L
    return float(np.abs(np.exp(1j * k * (np.cos(th) * x[sub] + np.sin(th) * y[sub])).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", required=True, help="Export4Publishing/043_.../tr.mat")
    ap.add_argument("--out", required=True)
    ap.add_argument("--archive", default=None, help="1000mW_3_1kBT.7z, to check its md5")
    ap.add_argument("--frames", type=int, default=30000)
    a = ap.parse_args()
    if a.archive:
        md5 = hashlib.md5(Path(a.archive).read_bytes()).hexdigest()
        if md5 != ARCHIVE_MD5:
            raise SystemExit(f"archive md5 {md5} != {ARCHIVE_MD5}")
    tr = sio.loadmat(a.mat)["tr"]
    tr = tr[np.lexsort((tr[:, 2], tr[:, 3]))]
    x, y, pid = tr[:, 0].astype(np.float64), tr[:, 1].astype(np.float64), tr[:, 3].astype(np.int64)
    sub = np.random.default_rng(0).choice(len(x), 40000, replace=False)
    Ls = np.linspace(15.5, 19.5, 801)
    L = float(Ls[int(np.argmax([amp(x, y, sub, l, 0.0) for l in Ls]))])
    th = 0.0
    for _ in range(3):
        ths = np.linspace(-0.03, 0.03, 121)
        th = float(ths[int(np.argmax([amp(x, y, sub, L, t) for t in ths]))])
        Ls = np.linspace(L - 0.05, L + 0.05, 201)
        L = float(Ls[int(np.argmax([amp(x, y, sub, l, th) for l in Ls]))])
    u = np.cos(th) * x + np.sin(th) * y
    h, e = np.histogram(np.mod(u, L), bins=68, range=(0, L))
    cut = 0.5 * (e[:-1] + e[1:])[int(np.argmin(h))]
    phase = np.mod(u - cut, L) - L / 2
    keep = np.concatenate([np.flatnonzero(pid == i)[: a.frames] for i in np.unique(pid)])
    np.savez_compressed(a.out, phase=phase[keep].astype(np.float32), pid=pid[keep], period=np.array(L),
                        tilt=np.array(th), source=np.array(f"{Path(a.mat).parent.name} tr.mat, first {a.frames} frames"))
    print(f"period {L:.4f} px, tilt {th:.5f} rad, |<e^iku>| {amp(x, y, sub, L, th):.4f}, rows {len(keep)}, "
          f"particles {len(np.unique(pid))}, sha256 {hashlib.sha256(Path(a.out).read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
