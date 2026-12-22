import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # the research repo
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(ROOT / "src"))                # markov_score, for parity tests
