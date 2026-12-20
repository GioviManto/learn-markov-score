"""Unit tests for read_e132's pieces that do not need E132's outputs."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools" / "core")]

import read_e132 as r  # noqa: E402


def test_exact_correction_vanishes_when_the_kernel_is_exact():
    assert np.abs(r.exact_correction(0.5, 0.3)).max() < 1e-12      # white noise is a first-order chain


def test_exact_correction_makes_the_gaussian_score_exact():
    H, t, L = 0.8, 0.2, 32
    c = r.exact_acf(H, L)
    i, j = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    a2, de = np.exp(-2 * t), 1 - np.exp(-2 * t)
    Q = a2 * c[np.abs(i - j)] + de * np.eye(L)
    P = a2 * c[1] ** np.abs(i - j) + de * np.eye(L)
    x = np.random.default_rng(0).standard_normal(L)
    eps_kernel, eps_true = np.sqrt(de) * np.linalg.solve(P, x), np.sqrt(de) * np.linalg.solve(Q, x)
    w = r.exact_correction(H, t)
    assert abs(eps_kernel[16] + w @ x - eps_true[16]) < 1e-10


def test_generation_file_names_match_the_driver():
    # e132_linear_correction._cell: f"{panel}_{fam}_{key}_s{seed}_n{n}_{arm}.npy" with key = float(H) or int(k)
    assert r.gen_name("B", "fgn", 0.45, 3, 2048, "base") == f"B_fgn_{float(0.45)}_s3_n2048_base.npy"
    assert r.gen_name("A", "hairpin", 0, 1, 16, "hybrid_linear") == f"A_hairpin_{0}_s1_n16_hybrid_linear.npy"


def test_half_gain_rule_when_the_network_does_not_gain():
    assert r.half_gain(1.0, 0.95, 0.9) == 1 and r.half_gain(1.0, 0.97, 0.9) == 0
    assert r.half_gain(1.0, 1.0, 1.02) == 1 and r.half_gain(1.0, 1.01, 1.02) == 0
