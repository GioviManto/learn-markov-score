"""EXPLORATORY: loaders for three real candidate first-order chains, and a data-only Markov screen.

Every loader returns dict(train=[segments], val=[segments], test=[segments], meta=...), each segment a contiguous
(L, D) float array in standardised units (mean / sd of the training block). Windows never cross a segment boundary.

  alanine   alanine dipeptide backbone dihedrals (phi, psi), 3 x 250 ns MD at 1 ps (mdshare, FU Berlin). D = 2.
            Each angle is cut at its least populated value (phi at 2.1 rad, psi at -1.9 rad) so that every basin is one
            contiguous region; 60/10/30 contiguous blocks of each trajectory.
  hairpin   DNA hairpin 20R55/4T extension at 13.24 pN (pymbar's optical-trap example, 0.1 ms), E98's column. D = 1.
  colloid   colloids in a periodic laser field (Zenodo 14931759, 25 Hz): the position along the periodic axis, taken
            modulo the period and cut at the barrier, which is EXACTLY Markov when the drift is periodic. D = 1.
            Particles are split into train / val / test by id.

The screen: discretise into bins, estimate the conditional mutual information I(c_{t+1}; c_{t-1} | c_t) in nats per step
(plug-in), and subtract the same estimate on a surrogate first-order chain of the same length drawn from the empirical
transition matrix. The excess is a coarse-grained upper bound on the second-order gain (lumping states itself breaks
Markovianity, so a continuous first-order process shows a small positive excess at coarse bins).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

EXT = Path(__file__).resolve().parents[3] / "data-external"  # next to the repository, not in git


def _split_blocks(y: np.ndarray, ftr=0.6, fva=0.1):
    n = len(y)
    a, b = int(ftr * n), int((ftr + fva) * n)
    return y[:a], y[a:b], y[b:]


def _standardise(parts: dict) -> dict:
    tr = np.concatenate(parts["train"])
    m, s = tr.mean(0), tr.std(0)
    out = {k: [((seg - m) / s).astype(np.float32) for seg in v] for k, v in parts.items()}
    out["meta"] = dict(mean=m.tolist(), sd=s.tolist())
    return out


def load_alanine(stride: int = 10) -> dict:
    z = np.load(EXT / "mdshare-alanine-dipeptide/alanine-dipeptide-3x250ns-backbone-dihedrals.npz", allow_pickle=False)
    parts = {"train": [], "val": [], "test": []}
    for k in z.files:
        a = z[k][::stride].astype(np.float64)
        phi = np.mod(a[:, 0] - 2.1, 2 * np.pi) + 2.1 - 2 * np.pi      # phi in [2.1 - 2 pi, 2.1)
        psi = np.mod(a[:, 1] + 1.9, 2 * np.pi) - 1.9                    # psi in [-1.9, 2 pi - 1.9)
        y = np.stack([phi, psi], 1)
        for name, blk in zip(("train", "val", "test"), _split_blocks(y)):
            parts[name].append(blk)
    out = _standardise(parts)
    out["meta"].update(name="alanine", D=2, dt_ps=stride)
    return out


def load_hairpin(step: int = 4) -> dict:
    d = EXT / "pymbar-hairpin-20R55_4T"
    X = np.loadtxt(d / "20R55_4T.trajectories")
    F = np.atleast_1d(np.loadtxt(d / "20R55_4T.forces"))
    col = int(np.flatnonzero(np.isclose(F, 13.24))[0])
    y = X[::step, col][:, None]
    tr, va, te = _split_blocks(y)
    out = _standardise({"train": [tr], "val": [va], "test": [te]})
    out["meta"].update(name="hairpin", D=1, dt_ms=0.1 * step)
    return out


def load_colloid(stride: int = 1, path: Path | None = None) -> dict:
    """Filled in once the archive is extracted: see colloid_prepare() which writes a compact .npz of phase tracks."""
    p = path or EXT / "zenodo-14931759-colloid-periodic/phase_tracks.npz"
    z = np.load(p, allow_pickle=False)
    phase, pid = z["phase"], z["pid"]                     # concatenated tracks with a particle id per row
    ids = np.unique(pid)
    rng = np.random.default_rng(0)
    perm = rng.permutation(ids)
    ntr, nva = int(0.6 * len(ids)), int(0.1 * len(ids))
    which = {i: ("train" if r < ntr else "val" if r < ntr + nva else "test") for r, i in enumerate(perm)}
    parts = {"train": [], "val": [], "test": []}
    bounds = np.flatnonzero(np.diff(pid) != 0) + 1
    for seg_p, seg in zip(np.split(pid, bounds), np.split(phase, bounds)):
        seg = seg[::stride]
        if len(seg) >= 64:
            parts[which[int(seg_p[0])]].append(seg[:, None])
    out = _standardise(parts)
    out["meta"].update(name="colloid", D=1, dt_s=stride / 25.0, period_px=float(z["period"]))
    return out


# ------------------------------------------------------------------ the data-only Markov screen
def _discretise(segs, bins: int):
    allv = np.concatenate(segs)
    D = allv.shape[1]
    edges = [np.quantile(allv[:, j], np.linspace(0, 1, bins + 1)[1:-1]) for j in range(D)]
    out = []
    for s in segs:
        c = np.zeros(len(s), dtype=np.int64)
        for j in range(D):
            c = c * bins + np.searchsorted(edges[j], s[:, j])
        out.append(c)
    return out


def _cmi(cs, K: int) -> float:
    """Plug-in I(c_{t+1}; c_{t-1} | c_t) over all triples inside each segment."""
    trip = np.concatenate([np.stack([c[:-2], c[1:-1], c[2:]], 1) for c in cs if len(c) > 2])
    a, b, c = trip[:, 0], trip[:, 1], trip[:, 2]
    n = len(trip)

    def H(*cols):
        key = np.zeros(n, dtype=np.int64)
        for col in cols:
            key = key * K + col
        _, cnt = np.unique(key, return_counts=True)
        p = cnt / n
        return -(p * np.log(p)).sum()

    return float(H(a, b) + H(b, c) - H(b) - H(a, b, c))


def markov_screen(segs, bins: int, seed: int = 0) -> dict:
    cs = _discretise(segs, bins)
    K = int(max(c.max() for c in cs)) + 1
    cmi = _cmi(cs, K)
    # first-order surrogate with the same segment lengths and the empirical transition matrix
    T = np.zeros((K, K))
    for c in cs:
        np.add.at(T, (c[:-1], c[1:]), 1)
    rows = T.sum(1)
    P = np.where(rows[:, None] > 0, T / np.maximum(rows[:, None], 1), 1.0 / K)
    cum = np.cumsum(P, 1)
    rng = np.random.default_rng(seed)
    sur = []
    for c in cs:
        s = np.empty(len(c), dtype=np.int64)
        s[0] = c[0]
        u = rng.random(len(c))
        for t in range(1, len(c)):
            s[t] = min(int(np.searchsorted(cum[s[t - 1]], u[t])), K - 1)
        sur.append(s)
    floor = _cmi(sur, K)
    return dict(bins=bins, states=K, cmi=cmi, surrogate=floor, excess=cmi - floor)


if __name__ == "__main__":
    import sys
    which = sys.argv[1]
    if which == "alanine":
        for st in (1, 2, 5, 10, 20, 50):
            d = load_alanine(st)
            segs = d["train"]
            print("alanine stride", st, "ps  points", sum(len(s) for s in segs),
                  {b: round(markov_screen(segs, b)["excess"], 4) for b in (6, 10)}, flush=True)
    elif which == "hairpin":
        for st in (1, 2, 4, 8, 16):
            d = load_hairpin(st)
            print("hairpin step", st, " points", len(d["train"][0]),
                  {b: round(markov_screen(d["train"], b)["excess"], 4) for b in (10, 30)}, flush=True)
    elif which == "colloid":
        for st in (1, 2, 4, 8):
            d = load_colloid(st)
            print("colloid stride", st, " points", sum(len(s) for s in d["train"]),
                  {b: round(markov_screen(d["train"], b)["excess"], 4) for b in (10, 30)}, flush=True)
