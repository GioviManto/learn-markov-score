"""Run notebook cells in one namespace and write an executed .ipynb, with no Jupyter kernel.

Each builder in this folder lists its cells with `nb.md(...)` and `nb.code(...)` and calls `nb.build(name)`:

    .venv/bin/python tools/notebooks/nb01_gaussian_laplace.py

The cells run in order, from the notebooks/ folder (as Jupyter runs them), so `import chainlab` works. Printed output
and every matplotlib figure are stored as cell outputs, so the file reads as an executed notebook and still runs as an
ordinary one. Every figure must pass the paper's prose-and-symbol gate (tools/figstyle.py, F1/F2) before it is stored.
"""
from __future__ import annotations

import base64
import contextlib
import io
import os
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat

ROOT = Path(__file__).resolve().parents[2]
NB_DIR = ROOT / "notebooks"
PNG_DPI = 150


class Notebook:
    def __init__(self) -> None:
        self.cells: list[tuple[str, str]] = []

    def md(self, src: str) -> None:
        self.cells.append(("markdown", src.strip("\n")))

    def code(self, src: str) -> None:
        self.cells.append(("code", src.strip("\n")))

    def build(self, name: str) -> Path:
        os.chdir(NB_DIR)
        sys.path.insert(0, str(NB_DIR))
        import chainlab  # the figure gate lives with the paper's figstyle

        nb = nbformat.v4.new_notebook()
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nb.metadata["language_info"] = {"name": "python"}
        ns: dict = {"__name__": "__main__"}
        count, t_start = 0, time.time()
        for kind, src in self.cells:
            if kind == "markdown":
                nb.cells.append(nbformat.v4.new_markdown_cell(src))
                continue
            count += 1
            buf = io.StringIO()
            t0 = time.time()
            with contextlib.redirect_stdout(buf):
                exec(compile(src, f"<{name} cell {count}>", "exec"), ns)  # noqa: S102 -- running the cells is the point
            outputs = []
            if buf.getvalue():
                outputs.append(nbformat.v4.new_output("stream", name="stdout", text=buf.getvalue()))
            for png in _figures_png(chainlab.fs, f"{name} cell {count}"):
                outputs.append(nbformat.v4.new_output("display_data",
                                                      data={"image/png": png, "text/plain": "<Figure>"}))
            nb.cells.append(nbformat.v4.new_code_cell(src, execution_count=count, outputs=outputs))
            print(f"cell {count}: {time.time() - t0:.1f} s", flush=True)
            if buf.getvalue():
                print("   " + buf.getvalue().strip().replace("\n", "\n   "), flush=True)
        nbformat.validate(nb)
        out = NB_DIR / name
        nbformat.write(nb, out)
        print(f"wrote {out} ({time.time() - t_start:.0f} s)")
        return out


def _figures_png(fs, where: str) -> list[str]:
    out = []
    for num in plt.get_fignums():
        fig = plt.figure(num)
        bad = fs._violations(fig)
        if bad:
            msg = "\n".join(f"  {label!r}: {why}" for label, why in bad)
            raise SystemExit(f"figure gate refused a figure in {where}:\n{msg}")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=PNG_DPI, bbox_inches="tight")
        out.append(base64.b64encode(buf.getvalue()).decode())
    plt.close("all")
    return out
