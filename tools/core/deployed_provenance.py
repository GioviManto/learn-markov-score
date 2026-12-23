#!/usr/bin/env python
"""Which commit ran? For runs whose drivers did not record it (E139-E142).

Reads a checksum list of the files a cluster folder ran from, finds for each file the commits of this branch that hold exactly those bytes, and
writes params_provenance.json next to the outputs. With --manifest it also lists every result file with its checksum and the job that made it
(manifest.csv), so that freezing the manifest freezes the whole folder.

    ssh <cluster> 'cd <folder> && sha256sum packages/gridbp/src/gridbp/*.py src/markov_score/*.py experiments/{adaptive_data,e14*,e139*}.py' > sums.txt
    python tools/core/deployed_provenance.py --sums sums.txt --out outputs/hpc_E140 [--manifest stacks] [--note "..."]
"""
import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def git(*a) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, check=True).stdout


def commits_with(rel: str, sha: str, depth: int) -> list[str]:
    """Commits that changed `rel` and left it with these bytes, newest first."""
    out = []
    for c in git("log", f"-{depth}", "--format=%H", "--", rel).decode().split():
        if hashlib.sha256(git("show", f"{c}:{rel}")).hexdigest() == sha:
            out.append(c)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sums", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default="", help="the subfolder with one result file per stack or problem")
    ap.add_argument("--note", default="")
    ap.add_argument("--depth", type=int, default=40)
    a = ap.parse_args()
    files, unmatched, newest = {}, [], []
    order = {c: i for i, c in enumerate(git("log", "--format=%H").decode().split())}
    for line in Path(a.sums).read_text().splitlines():
        sha, rel = line.split(maxsplit=1)
        if not git("ls-files", "--", rel):
            continue                                                 # not a file of this branch
        hit = commits_with(rel, sha, a.depth)
        files[rel] = dict(sha256=sha, commit=hit[0][:7] if hit else None)
        (newest.append(hit[0]) if hit else unmatched.append(rel))
    commit = min(newest, key=order.__getitem__)                      # the newest of the per-file commits
    # one commit describes the folder only if every file still had these bytes there
    same = [r for r, v in files.items() if hashlib.sha256(git("show", f"{commit}:{r}")).hexdigest() != v["sha256"]]
    out = Path(a.out)
    rec = dict(git_commit=commit, written="after the run, from the checksums of the files on the cluster", note=a.note,
               files_that_differ_at_this_commit=same, files_in_no_commit=unmatched, files=files)
    (out / "params_provenance.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(f"{out}: commit {commit[:7]}, {len(files)} files checked, {len(same)} differ at that commit {same}, {len(unmatched)} in no commit {unmatched}")
    if a.manifest:
        rows = []
        for f in sorted((out / a.manifest).iterdir()):
            if f.suffix in (".json", ".npz"):
                lock = f.with_suffix(".lock")
                rows.append(dict(file=f"{a.manifest}/{f.name}", sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                                 job=lock.read_text().split("_")[0] if lock.exists() else ""))
        with open(out / "manifest.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, ["file", "sha256", "job"])
            w.writeheader()
            w.writerows(rows)
        print(f"manifest: {len(rows)} files from {len({r['job'] for r in rows})} jobs")


if __name__ == "__main__":
    main()
