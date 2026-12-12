"""tools/paper_figs/tex_bold: the lowest printed entry of each column is bold, ties included."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "paper_figs"))
from tex_bold import bold_column_min


def test_lowest_per_column_and_ties():
    rows = [["0.2518", "13.0"], ["0.2703", "13.0"], ["0.2518", "1{,}024"]]
    out = bold_column_min(rows)
    assert out[0] == [r"\textbf{0.2518}", r"\textbf{13.0}"]
    assert out[1] == ["0.2703", r"\textbf{13.0}"]
    assert out[2] == [r"\textbf{0.2518}", "1{,}024"]
    assert rows[0][0] == "0.2518"            # input not mutated


def test_empty():
    assert bold_column_min([]) == []
