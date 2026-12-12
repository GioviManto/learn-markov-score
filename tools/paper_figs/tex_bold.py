"""Bold the best entry of each column of a LaTeX results table (the user, 12 Dec 2026: "use bold for the best").

The best is the LOWEST value as printed (all entries are losses), so ties at the printed precision are all bold.
Reference rows (the linear denoiser, a floor) are not passed in and are never bold.
"""
from __future__ import annotations


def _num(s: str) -> float:
    return float(s.replace("{,}", "").replace(",", ""))


def bold_column_min(rows: list[list[str]]) -> list[list[str]]:
    """rows: printed entries (one list per model, the same number of columns). Returns a new list with the lowest
    printed value of every column wrapped in \\textbf{}."""
    if not rows:
        return []
    out = [list(r) for r in rows]
    for j in range(len(rows[0])):
        vals = [_num(r[j]) for r in rows]
        lo = min(vals)
        for i, v in enumerate(vals):
            if v == lo:
                out[i][j] = rf"\textbf{{{rows[i][j]}}}"
    return out
