"""Keep a long fit's state in a file, so that a later process can go on from it.

    fit_auto(X, alpha, delta, checkpoint="fit.pt")       # killed after an hour? run the same line again

With a `deadline` (seconds since the epoch) the fit saves its state and raises OutOfTime at the first chance after it, which
suits a cluster's time limit. The file is a pickle: load only your own.
"""
from __future__ import annotations

import time
from pathlib import Path

import torch


class OutOfTime(RuntimeError):
    """The state is saved; the same call goes on from there."""


class Checkpoint:
    def __init__(self, path=None, *, every=120.0, deadline=None, clock=time.time):
        self.path, self.every, self.deadline, self.clock = Path(path) if path else None, every, deadline, clock
        self.kept = torch.load(self.path, map_location="cpu", weights_only=False) if self.path and self.path.exists() else {}
        self.start = self.last = clock()
        self.before = self.kept.get("spent", 0.0)

    def spent(self) -> float:
        """Seconds, those of the earlier processes included."""
        return self.before + self.clock() - self.start

    def get(self, key):
        return self.kept.get(key)

    def put(self, key, value, *, now=True):
        """`now=False`: only if the last write is `every` seconds old. A callable value is called when it is written. Without a path,
        finished parts (plain values) stay in memory, for later calls that are given the same object."""
        t = self.clock()
        late = self.deadline is not None and t > self.deadline
        if not self.path and not callable(value):
            self.kept[key] = value
        if self.path and (now or late or t - self.last >= self.every):
            self.kept[key] = value() if callable(value) else value
            self.kept["spent"], self.last = self.before + t - self.start, t
            tmp = self.path.with_name(self.path.name + ".tmp")
            torch.save(self.kept, tmp)
            tmp.replace(self.path)
        if late:
            raise OutOfTime(f"stopped after {self.spent():.0f} s" + (f"; {self.path} holds the state" if self.path else ""))

    def clear(self):
        if self.path:
            self.path.unlink(missing_ok=True)
