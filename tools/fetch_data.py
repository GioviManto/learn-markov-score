#!/usr/bin/env python
"""Download the public real-data sets that are not in git, check them against the registered checksums.

    python tools/fetch_data.py                      # -> ../data-external (hairpin, Spikefinder, alanine; ~50 MB)
    python tools/fetch_data.py --with-colloid       # also E106's colloid (510 MB archive, then phase_tracks.npz)
    python tools/fetch_data.py --dest DIR

Layout of DIR (the one every driver and the figure builder expect):

    pymbar-hairpin-20R55_4T/20R55_4T.{trajectories,forces}    E98, E106, E109, Fig. 8   pymbar example, MIT licence
    spikefinder/spikefinder.train.zip + train/spikefinder.train/   E88, E96, E97, E99, E109, Fig. 8   Berens et al. 2018
    mdshare-alanine-dipeptide/alanine-dipeptide-3x250ns-backbone-dihedrals.npz   E106, E109, Fig. 8   mdshare (FU Berlin)
    zenodo-14931759-colloid-periodic/phase_tracks.npz          E106 only (built by tools/core/prep_e106_colloid.py)

A file already present with the right checksum is not downloaded again. Standard library only, except the colloid
step (scipy, and py7zr, 7z or a tar that reads 7z, such as macOS's).
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FILES = [  # (path under DEST, url(s), algorithm, checksum)
    ("pymbar-hairpin-20R55_4T/20R55_4T.trajectories",
     ["https://raw.githubusercontent.com/choderalab/pymbar/master/examples/constant-force-optical-trap/processed-data/20R55_4T.trajectories",
      "https://raw.githubusercontent.com/choderalab/pymbar-examples/master/constant-force-optical-trap/processed-data/20R55_4T.trajectories"],
     "sha256", "4db83ce25b6c9b68b4fb2df284035f4ce3d3bd4b2e6ced8c4cb992a21e2c832f"),
    ("pymbar-hairpin-20R55_4T/20R55_4T.forces",
     ["https://raw.githubusercontent.com/choderalab/pymbar/master/examples/constant-force-optical-trap/processed-data/20R55_4T.forces",
      "https://raw.githubusercontent.com/choderalab/pymbar-examples/master/constant-force-optical-trap/processed-data/20R55_4T.forces"],
     "sha256", "7e04da5a767a310c8db1a1814be7413644598a5833652240628656112f33ce49"),
    ("spikefinder/spikefinder.train.zip",
     ["https://s3.amazonaws.com/neuro.datasets/challenges/spikefinder/spikefinder.train.zip"],
     "sha256", "a3ada9defe36449f7640c3bec53057fb9053d958b61c57097f948ab33ab5ef95"),
    ("mdshare-alanine-dipeptide/alanine-dipeptide-3x250ns-backbone-dihedrals.npz",
     ["http://ftp.imp.fu-berlin.de/pub/cmb-data/alanine-dipeptide-3x250ns-backbone-dihedrals.npz"],
     "sha256", "f5ad30768a7cf3451b3061cb2ecb7f7d1de8c13044534376d26a6653d4cd5717"),
]
COLLOID = ("zenodo-14931759-colloid-periodic/1000mW_3_1kBT.7z",
           ["https://zenodo.org/records/14931759/files/1000mW_3_1kBT.7z?download=1"],
           "md5", "cd35aa6a8295b15931592fc9a6906d06")
COLLOID_MAT = "Export4Publishing/043_25FPS_20X_1000W_03052024_sampledate_26042024/tr.mat"
COLLOID_NPZ_SHA256 = "3483433160936b90bd6c7bb568182eebdc2254055274a2e7bbf5a687bcb5757d"


def digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(dest: Path, rel: str, urls: list[str], algo: str, want: str) -> Path:
    path = dest / rel
    if path.is_file() and digest(path, algo) == want:
        print(f"  ok (present)  {rel}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    for url in urls:
        try:
            print(f"  downloading   {rel}  <- {url.split('?')[0]}", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "msd-fetch-data/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r, tmp.open("wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
        except OSError as e:
            print(f"    failed: {e}")
            continue
        got = digest(tmp, algo)
        if got == want:
            tmp.replace(path)
            print(f"  ok (checked)  {rel}")
            return path
        print(f"    {algo} mismatch: got {got}, registered {want}")
    tmp.unlink(missing_ok=True)
    raise SystemExit(f"could not fetch {rel} with the registered {algo}")


def unzip_spikefinder(dest: Path, zp: Path) -> None:
    out = dest / "spikefinder" / "train"
    if (out / "spikefinder.train" / "10.train.calcium.csv").is_file():
        print("  ok (present)  spikefinder/train/spikefinder.train/")
        return
    with zipfile.ZipFile(zp) as z:
        z.extractall(out)
    print("  extracted     spikefinder/train/spikefinder.train/")


def colloid(dest: Path) -> None:
    d = dest / "zenodo-14931759-colloid-periodic"
    npz = d / "phase_tracks.npz"
    if npz.is_file() and digest(npz, "sha256") == COLLOID_NPZ_SHA256:
        print("  ok (present)  zenodo-14931759-colloid-periodic/phase_tracks.npz")
        return
    arc = fetch(dest, *COLLOID)
    ex = d / "extracted"
    mat = ex / COLLOID_MAT
    if not mat.is_file():
        ex.mkdir(parents=True, exist_ok=True)
        try:
            import py7zr
            with py7zr.SevenZipFile(arc) as z:
                z.extract(path=ex, targets=[COLLOID_MAT])
        except ImportError:
            tool = shutil.which("7z") or shutil.which("7zz")
            cmd = ([tool, "x", f"-o{ex}", str(arc), COLLOID_MAT] if tool
                   else ["tar", "-xf", str(arc), "-C", str(ex), COLLOID_MAT])     # bsdtar (macOS) reads 7z
            subprocess.run(cmd, check=True)
    subprocess.run([sys.executable, str(ROOT / "tools" / "core" / "prep_e106_colloid.py"), "--mat", str(mat),
                    "--out", str(npz)], check=True)
    got = digest(npz, "sha256")
    status = "ok (checked)" if got == COLLOID_NPZ_SHA256 else f"WARNING sha256 {got} differs from E106's input"
    print(f"  {status}  zenodo-14931759-colloid-periodic/phase_tracks.npz")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dest", type=Path, default=ROOT.parent / "data-external")
    ap.add_argument("--with-colloid", action="store_true", help="E106's colloid: a 510 MB archive from Zenodo")
    a = ap.parse_args()
    dest = a.dest.resolve()
    print(f"data -> {dest}")
    paths = {rel: fetch(dest, rel, urls, algo, want) for rel, urls, algo, want in FILES}
    unzip_spikefinder(dest, paths["spikefinder/spikefinder.train.zip"])
    if a.with_colloid:
        colloid(dest)
    print("\nFor the figures and the experiments, export:\n"
          f"  export MSD_DATA_EXTERNAL={dest}                                         # make paper-figures\n"
          f"  export MSD_DATA_DIR={dest}                                              # E106, E109\n"
          f"  export MSD_HAIRPIN_DIR={dest}/pymbar-hairpin-20R55_4T                   # E98, E109\n"
          f"  export MSD_SPIKEFINDER_DIR={dest}/spikefinder/train/spikefinder.train   # E88, E96, E97, E99, E109")


if __name__ == "__main__":
    main()
