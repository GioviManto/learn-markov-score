"""tools/registry.py --index: one row per registered experiment, its stage and the verdict its status records."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import registry


def test_stage_follows_the_furthest_step_the_status_records():
    assert registry.stage({"status": "REGISTERED 2026-11-27 (before any code)"}) == "registered"
    assert registry.stage({"status": "REGISTERED 2026-12-13; SUBMITTED 2026-12-13 (see deployment)"}) == "run"
    assert registry.stage({"status": "FROZEN E75 2026-11-13T11:18:38Z; REGISTERED 2026-11-10 (not run)"}) == "frozen"
    assert registry.stage({"status": "REGISTERED 2026-11-20", "frozen_outputs": {"outputs/x/a.csv": "0"}}) == "frozen"
    assert registry.stage({"status": "FROZEN hpc_E113 2026-12-13; READ 2026-12-13 (G1 G2 PASS)"}) == "read"
    assert registry.stage({"status": "FROZEN and READ 2026-11-06 (P1 CONFIRMED)"}) == "read"
    assert registry.stage({"status": "WITHDRAWN 2026-10-02: superseded"}) == "withdrawn"
    assert registry.stage({"status": "REGISTERED; THREAD 2026-10-02 (spread)"}) == "registered"   # READ only as a word


def test_verdict_is_the_bracket_after_read_or_the_text_after_its_colon():
    assert registry.verdict("FROZEN x; READ 2026-12-13 (G1 G2 PASS; P1-P4 CONFIRMED); REGISTERED") == "G1 G2 PASS; P1-P4 CONFIRMED"
    assert registry.verdict("FROZEN and READ 2026-11-06 (P1 CONFIRMED (narrowly); P2 FALSIFIED)") == \
        "P1 CONFIRMED (narrowly); P2 FALSIFIED"
    assert registry.verdict("FROZEN and READ 2026-11-01: P1 CONFIRMED; P3 FALSIFIED; FROZEN y") == "P1 CONFIRMED; P3 FALSIFIED"
    assert registry.verdict("FROZEN E75 2026-11-13; REGISTERED 2026-11-10 (not run)") == ""
    assert registry.verdict("READ 2026-10-31: P1 CONFIRMED; P3 FALSIFIED (ties at 0.5). Code 32d0da9, jobs 728409.") == \
        "P1 CONFIRMED; P3 FALSIFIED (ties at 0.5)"                     # the verdict ends with its sentence


def test_an_outcome_field_means_the_entry_was_read():
    assert registry.stage({"status": "FROZEN E58 2026-11-02", "outcome": {"read": "2026-11-02", "P1": "CONFIRMED."}}) == "read"
    assert registry.stage({"status": "FROZEN hpc_E86 2026-11-21", "read_2026-11-21": "tools/core/read_e86.py on"}) == "read"
    assert registry.stage({"status": "FROZEN x", "outcome_fixed_h": {"P4": "CONFIRMED"}}) == "read"
    assert registry.stage({"status": "FROZEN x", "reader": "tools/core/read_x.py"}) == "frozen"   # a reader is not a reading
    assert registry.stage({"status": "WITHDRAWN 2026-10-02", "outcome": "never run"}) == "withdrawn"


def test_outcome_verdict_quotes_the_verdict_word_of_each_prediction_gate_and_result():
    entry = {"outcome": {"read": "2026-11-02, read_e58.py", "P1": "CONFIRMED: below", "P2": "CONFIRMED.",
                         "P3": "CONFIRMED (narrowly)", "P4": "FALSIFIED at one cell: T0.3", "G2": "E03's MLP reproduced",
                         "D1": "Descriptive: on wind"},
             "outcome_fixed_h": {"P5": "HALF FALSIFIED AS WRITTEN: the density RISES"}}
    assert registry.outcome_verdict(entry) == "P1-P3 CONFIRMED; P4 FALSIFIED; P5 HALF FALSIFIED AS WRITTEN"
    assert registry.outcome_verdict({"read_2026-12-07": {"reader": "x", "verdicts": {"P1": "confirmed (8/8)", "P2": "confirmed"}}}) \
        == "P1 P2 CONFIRMED"
    assert registry.outcome_verdict({"outcome": {"gate": "PASSED, run here", "R1": "NOT TESTABLE AS STATED, because"}}) == \
        "gate PASSED; R1 NOT TESTABLE AS STATED"
    assert registry.outcome_verdict({"outcome": {"P2": "CONFIRMED ABOVE THE PEAK, FALSIFIED BELOW IT. lmmse"}}) == \
        "P2 CONFIRMED ABOVE THE PEAK, FALSIFIED BELOW IT"
    assert registry.outcome_verdict({"outcome": "INCONCLUSIVE for its stated purpose (16 Sep): the window"}) == "INCONCLUSIVE"


def test_outcome_verdict_is_empty_unless_it_reads_off_unambiguously():
    assert registry.outcome_verdict({"outcome_a": {"P1": "CONFIRMED"}, "outcome_b": {"P1": "FALSIFIED"}}) == ""   # read twice
    assert registry.outcome_verdict({"outcome": {"P1 first half": "CONFIRMED", "P1 second half": "FALSIFIED"}}) == ""
    assert registry.outcome_verdict({"outcome": {"P1": "Grid BP CONFIRMED: at (401, 8)", "Q6": "NO"}}) == ""
    assert registry.outcome_verdict({"outcome": "Agrees with E02a to 0.001"}) == ""
    assert registry.outcome_verdict({"read_2026-11-21": "tools/core/read_e86.py: P1 CONFIRMED"}) == ""


def test_index_has_one_row_per_registry_entry_in_numeric_order():
    text = registry.index_markdown()
    ids = sorted((p.stem for p in (ROOT / "experiments" / "registry").glob("E*.json")), key=registry.id_key)
    rows = [line for line in text.splitlines() if line.startswith("| [E")]
    shown = [r.split("]")[0][3:] for r in rows]
    assert shown == ids
    assert shown.index("E20") < shown.index("E100")          # numeric, not lexicographic
    e119 = next(r for r in rows if r.startswith("| [E119]"))
    status = json.loads((ROOT / "experiments" / "registry" / "E119.json").read_text())["status"]
    assert registry.verdict(status) and registry.verdict(status) in e119


def test_the_committed_index_matches_the_registry():
    assert registry.INDEX.read_text() == registry.index_markdown(), \
        "docs/REGISTRY_INDEX.md is out of date: run python tools/registry.py --index"


def test_table_cells_never_break_the_markdown_table():
    row = registry.index_row("E999", {"script": "experiments/a.py --x 1", "status": "READ 2026-01-01 (P1 | P2 CONFIRMED)"})
    assert row.count(" | ") == 3 and r"P1 \| P2" in row and "--x" not in row
