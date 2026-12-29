#!/usr/bin/env python
"""Registry sync: read every registered experiment's output directory and report its provenance.

`registry.py --sync` prints, for each experiments/registry/<id>.json, the output
directory, whether the params files exist, the commit(s) recorded, whether the code path
was dirty at run time, the resolved config hash, and the row count of the main CSV; it
then writes the commit and status back into the `commit` column of
docs/EXPERIMENT_REGISTRY.md for rows whose id matches. Nothing else in the document is
touched. `registry.py --check` exits non-zero if any DONE experiment lacks a clean
provenance record (the CI gate for citing a result).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "experiments" / "registry"
DOC = ROOT / "docs" / "EXPERIMENT_REGISTRY.md"
OUTPUT_DIRS = {"E01": "E01", "E02": "E02a", "E02a": "E02a", "E02b": "E02b", "E03": "E03", "E04": "E04", "E05": "E05", "E06": "E06", "E07": "E07", "E08": "E08", "E09": "E09", "E06b": "E06b", "E10": "E10", "E02a_v1": "E02a_v1", "E11": "E11", "E12": "E12", "E13": "E13", "E06c": "E06c", "E07b": "E07b", "E07c": "E07c", "E11b": "E11b", "E12b": "E12b", "E14": "E14", "E15": "E15", "E16": "E16", "E17": "E17", "E18": "E18", "E19": "E19", "E20": "E20", "E21": "E21", "E14b": "E14b", "E13x": "E13x", "E22": "hpc_E22c", "E23": "hpc_E23", "E24": "hpc_E24gpu2", "E25": "hpc_E25m_s0", "E26": "hpc_E26", "E27": "hpc_E27", "E28": "hpc_E28", "E29": "hpc_E29", "E30": "hpc_E30_s0", "E31": "hpc_E31_bigru", "E32": "E32", "E33": "hpc_E33k_s0", "E34": "hpc_E34c", "E35": "E35", "E36": "E36", "E35x": "hpc_E35x_s0", "E36x": "hpc_E36x_s0", "E41": "hpc_E41_s0", "E42": "hpc_E42_s0", "E46": "hpc_E46_s0", "E43": "hpc_E43a_s0", "E45": "E45", "E50": "E50", "E44": "hpc_E44_s0", "E47": "E47a", "E48": "hpc_E48_s0", "E49": "hpc_E49_s0", "E37": "E37", "E38": "hpc_E38", "E39": "E39", "E40": "E40", "E51": "E51", "E52": "E52", "E53": "E53", "E54": "E54"}
MAIN_CSV = {"E01": "closure_gap.csv", "E02a": "capacity.csv", "E02b": "family.csv", "E03": "confirm.csv", "E04": "refinement.csv",
            "E05": "generation.csv", "E06": "levels.csv", "E07": "ladder.csv", "E08": "misspecification.csv", "E09": "floor.csv", "E06b": "levels.csv", "E10": "evidence.csv", "E02a_v1": "capacity.csv", "E11": "grid.csv", "E12": "ladder.csv", "E13": "regimes.csv", "E06c": "levels.csv", "E07b": "ladder.csv", "E07c": "ladder.csv", "E11b": "grid.csv", "E12b": "ladder.csv", "E14": "regimes.csv", "E15": "locality.csv", "E16": "edgeworth.csv", "E17": "bias.csv", "E18": "closure_wide.csv", "E19": "moments.csv", "E20": "selection.csv", "E21": "information.csv", "E14b": "regimes.csv", "E13x": "regimes.csv", "hpc_E22c": "shapes.csv", "hpc_E23": "representation.csv", "hpc_E24gpu2": "cost.csv", "hpc_E25m_s4": "information_ladder.csv", "hpc_E25m_s8": "information_ladder.csv", "hpc_E25m_s0": "information_ladder.csv", "hpc_E25m_s12": "information_ladder.csv", "hpc_E25v3_s0": "information_ladder.csv", "hpc_E25v3_s4": "information_ladder.csv", "hpc_E25v3_s8": "information_ladder.csv", "hpc_E25v3_s12": "information_ladder.csv", "hpc_E26": "generation.csv", "hpc_E27": "direct.csv", "hpc_E28": "per_level.csv", "hpc_E29": "ladder.csv", "hpc_E30_s0": "joint.csv", "hpc_E30_s4": "joint.csv", "hpc_E30_s8": "joint.csv", "hpc_E30_s12": "joint.csv", "hpc_E31_window": "ladder.csv", "hpc_E31_mlp": "ladder.csv", "hpc_E31_bigru": "ladder.csv", "hpc_E31_tf": "ladder.csv", "hpc_E31_tcn": "ladder.csv", "hpc_E31_unet": "ladder.csv", "E32": "ladder.csv", "hpc_E33k_s0": "kernels.csv", "hpc_E33k_s4": "kernels.csv", "hpc_E33k_s8": "kernels.csv", "hpc_E33k_s12": "kernels.csv", "hpc_E33q_s0": "kernels.csv", "hpc_E33q_s4": "kernels.csv", "hpc_E33q_s8": "kernels.csv", "hpc_E33q_s12": "kernels.csv", "hpc_E33o": "oracles.csv", "hpc_E33n": "screening.csv", "hpc_E33n_s0": "nets.csv", "hpc_E33n_s8": "nets.csv", "hpc_E34c": "clean.csv", "hpc_E34p": "physics.csv", "E34": "physics.csv", "E35": "augmented.csv", "E36": "oracles.csv", "E34_learned": "learned.csv", "E34_learned_pair": "learned.csv", "hpc_E24x": "cost.csv", "hpc_E24x_gpu": "cost.csv", "hpc_E27x": "cost.csv", "hpc_E27big_excl": "cost.csv", "hpc_E35x_s0": "augmented.csv", "hpc_E35x_s8": "augmented.csv", "hpc_E36x_s0": "clean.csv", "hpc_E36x_s8": "clean.csv", "hpc_E41_s0": "kernels.csv", "hpc_E41_s2": "kernels.csv", "hpc_E41_s4": "kernels.csv", "hpc_E41_s6": "kernels.csv", "hpc_E42_s0": "kernels.csv", "hpc_E42_s4": "kernels.csv", "hpc_E42_s8": "kernels.csv", "hpc_E42_s12": "kernels.csv", "hpc_E43a_s0": "kernels.csv", "hpc_E43a_s4": "kernels.csv", "hpc_E43a_s8": "kernels.csv", "hpc_E43a_s12": "kernels.csv", "hpc_E43b_s0": "kernels.csv", "hpc_E43b_s4": "kernels.csv", "E45": "inpainting.csv", "E50": "commitment.csv", "hpc_E47b_s0": "kernels.csv", "hpc_E47b_s4": "kernels.csv", "hpc_E49_s0": "kernels.csv", "hpc_E49_s4": "kernels.csv", "hpc_E48_s0": "clean.csv", "hpc_E48_s4": "clean.csv", "hpc_E48_s8": "clean.csv", "hpc_E48_s12": "clean.csv", "E47a": "refinement.csv", "E47c": "refinement.csv", "hpc_E47t": "scaling.csv", "hpc_E44_s0": "quench.csv", "hpc_E44_s4": "quench.csv", "hpc_E46_s0": "symmetry.csv", "hpc_E46_s8": "symmetry.csv", "E37": "distribution.csv", "hpc_E38": "memory.csv", "E38": "memory.csv", "E39": "sanity.csv", "E40": "fft.csv", "E51": "readings.csv", "E52": "spectrum.csv", "E53": "sites.csv", "E54": "nets.csv"}


SCRIPTS = {"E01": "e01_information_decay.py", "E02a": "e02_capacity.py", "E02b": "e02_capacity.py", "E03": "e03_baselines.py", "E04": "e04_refinement.py",
           "E05": "e05_generation.py", "E06": "e06_learning_through_noise.py", "E07": "e07_phase_diagram.py", "E08": "e08_misspecification.py", "E09": "e09_capacity_floor.py", "E06b": "e06_learning_through_noise.py", "E10": "e10_capacity_evidence.py", "E02a_v1": "e02_capacity.py", "E11": "e11_grid_validation.py", "E12": "e12_sample_complexity.py", "E13": "e13_regime_sweep.py", "E06c": "e06_learning_through_noise.py", "E07b": "e07_phase_diagram.py", "E07c": "e07_phase_diagram.py", "E11b": "e11_grid_validation.py", "E12b": "e12_sample_complexity.py", "E14": "e14_regime_baselines.py", "E15": "e15_locality_floor.py", "E16": "e16_edgeworth_oracle.py", "E17": "e17_misspec_bias.py", "E18": "e18_closure_wide.py", "E19": "e19_moment_estimators.py", "E20": "e20_evidence_selection.py", "E21": "e21_information_curve.py", "E14b": "e14_regime_baselines.py", "E13x": "e13_regime_sweep.py", "hpc_E22c": "e22_message_shapes.py", "hpc_E23": "e23_representation.py", "hpc_E24gpu2": "e24_inference_cost.py", "hpc_E25m_s0": "exp_34_information_ladder.py", "hpc_E26": "e05_generation.py", "hpc_E27": "e27_direct_sampler.py", "hpc_E28": "e28_per_level_ranking.py", "hpc_E29": "e29_matched_parameters.py", "hpc_E30_s0": "e30_joint_ladder.py", "hpc_E30_s4": "e30_joint_ladder.py", "hpc_E30_s8": "e30_joint_ladder.py", "hpc_E30_s12": "e30_joint_ladder.py", "hpc_E31_window": "e29_matched_parameters.py", "hpc_E31_mlp": "e29_matched_parameters.py", "hpc_E31_bigru": "e29_matched_parameters.py", "hpc_E31_tf": "e29_matched_parameters.py", "hpc_E31_tcn": "e29_matched_parameters.py", "hpc_E31_unet": "e29_matched_parameters.py", "E32": "e32_field_oracles.py", "hpc_E33k_s0": "e33_field_learning.py", "hpc_E33k_s4": "e33_field_learning.py", "hpc_E33k_s8": "e33_field_learning.py", "hpc_E33k_s12": "e33_field_learning.py", "hpc_E33q_s0": "e33_field_learning.py", "hpc_E33q_s4": "e33_field_learning.py", "hpc_E33q_s8": "e33_field_learning.py", "hpc_E33q_s12": "e33_field_learning.py", "hpc_E33o": "e33_field_learning.py", "hpc_E33n": "e33_field_learning.py", "hpc_E33n_s0": "e33_field_learning.py", "hpc_E33n_s8": "e33_field_learning.py", "hpc_E34c": "e34_field_physics.py", "hpc_E34p": "e34_field_physics.py", "E34": "e34_field_physics.py", "E35": "e35_state_augmentation.py", "E36": "e36_stride_protocol.py", "E34_learned": "e34_field_physics.py", "E34_learned_pair": "e34_field_physics.py", "hpc_E24x": "e24_inference_cost.py", "hpc_E24x_gpu": "e24_inference_cost.py", "hpc_E27x": "e27_direct_sampler.py", "hpc_E27big_excl": "e27_direct_sampler.py", "hpc_E35x_s0": "e35_state_augmentation.py", "hpc_E35x_s8": "e35_state_augmentation.py", "hpc_E36x_s0": "e36_stride_protocol.py", "hpc_E36x_s8": "e36_stride_protocol.py", "hpc_E41_s0": "e33_field_learning.py", "hpc_E41_s2": "e33_field_learning.py", "hpc_E41_s4": "e33_field_learning.py", "hpc_E41_s6": "e33_field_learning.py", "hpc_E42_s0": "e33_field_learning.py", "hpc_E42_s4": "e33_field_learning.py", "hpc_E42_s8": "e33_field_learning.py", "hpc_E42_s12": "e33_field_learning.py", "hpc_E43a_s0": "e43_free_kernel.py", "hpc_E43a_s4": "e43_free_kernel.py", "hpc_E43a_s8": "e43_free_kernel.py", "hpc_E43a_s12": "e43_free_kernel.py", "hpc_E43b_s0": "e43_free_kernel.py", "hpc_E43b_s4": "e43_free_kernel.py", "E45": "e45_inpainting.py", "E50": "e50_speciation.py", "hpc_E47b_s0": "e47_coarse_grid.py", "hpc_E47b_s4": "e47_coarse_grid.py", "hpc_E49_s0": "e43_free_kernel.py", "hpc_E49_s4": "e43_free_kernel.py", "hpc_E48_s0": "e36_stride_protocol.py", "hpc_E48_s4": "e36_stride_protocol.py", "hpc_E48_s8": "e36_stride_protocol.py", "hpc_E48_s12": "e36_stride_protocol.py", "E47a": "e32_field_oracles.py", "E47c": "e04_refinement.py", "hpc_E47t": "e24_inference_cost.py", "hpc_E44_s0": "e44_quench.py", "hpc_E44_s4": "e44_quench.py", "hpc_E46_s0": "e46_symmetry_diagnostic.py", "hpc_E46_s8": "e46_symmetry_diagnostic.py", "E37": "e37_domain_distribution.py", "hpc_E38": "e38_memory.py", "E38": "e38_memory.py", "E39": "e39_gaussian_sanity.py", "E40": "e40_fft_bp.py", "E51": "e51_kernel_readings.py", "E52": "e52_log_partition.py", "E53": "e53_site_polarisation.py", "E54": "e54_field_dsm.py"}


# E55 (26 Oct 2026): one output directory per part and shard (hpc/icml_submit.sh e55-*), all owned by E55.
_E55_CELLS = ("T0.3_h1_L32", "T0.3_h0.5_L64", "T0.3_h0.25_L128", "T0.5_iso_L32", "T1_iso_L32", "T2_iso_L32", "T0.3_h1_L128", "T0.3_h1_L512")
_E55_DIRS = {"hpc_E55_oracles": "oracles.csv", "hpc_E55_timing": "timing.csv", "hpc_E55_winners": "winners.json",
             **{f"hpc_E55_screen_{c}": "screening.csv" for c in _E55_CELLS},
             **{f"hpc_E55_nets_{c}": "nets.csv" for c in _E55_CELLS},
             **{f"hpc_E55_energy_{c}": "kernels.csv" for c in _E55_CELLS},
             **{f"hpc_E55_pair_{c}": "pair.csv" for c in _E55_CELLS},
             **{f"hpc_E55_kern_{c}": "kernels.csv" for c in _E55_CELLS}, "hpc_E55_timing8": "timing.csv", "hpc_E55_cost": "cost.csv",
             **{f"hpc_E55_gen_{c}": "generation.csv" for c in _E55_CELLS}}
OUTPUT_DIRS["E55"] = "hpc_E55_oracles"
MAIN_CSV.update(_E55_DIRS)
SCRIPTS.update({d: "e55_unet_energy.py" for d in _E55_DIRS})

# E56 (29 Oct 2026): the dev parts (timing, screen) in one directory, the confirmatory fits in four by seed (N-27).
_E56_DIRS = {"hpc_E56_dev": "timing.csv", **{f"hpc_E56_s{s}": "kernels.csv" for s in (0, 4, 8, 12)}}
OUTPUT_DIRS["E56"] = "hpc_E56_s0"
MAIN_CSV.update(_E56_DIRS)
SCRIPTS.update({d: "e56_kernel_families.py" for d in _E56_DIRS})

# E57 (30 Oct 2026): one directory per chain and part (dev timing, kernels, networks), shards by seed where needed (N-27).
_E57_CHAINS = ("bimodal", "tanh", "hetero")
_E57_DIRS = {"hpc_E57_dev": "timing.csv", **{f"hpc_E57_kern_{c}": "kernels.csv" for c in _E57_CHAINS},
             **{f"hpc_E57_nets_{c}": "nets.csv" for c in _E57_CHAINS}}
OUTPUT_DIRS["E57"] = "hpc_E57_kern_bimodal"
MAIN_CSV.update(_E57_DIRS)
SCRIPTS.update({d: "e57_chain_families.py" for d in _E57_DIRS})

# E58 (31 Oct 2026): clean-data kernels per (chain, seed half) and per field cell, one directory for the networks (N-27).
_E58_DIRS = {**{f"hpc_E58_kern_{c}": "kernels.csv" for c in ("lap_s0", "lap_s8", "T0.3_h1_L32", "T1_iso_L32")},
             "hpc_E58_nets": "nets.csv"}
OUTPUT_DIRS["E58"] = "hpc_E58_kern_lap_s0"
MAIN_CSV.update(_E58_DIRS)
SCRIPTS.update({d: "e58_clean_kernel.py" for d in _E58_DIRS})

# E59 (1 Nov 2026): one directory, both benchmarks, both scenarios, every method.
OUTPUT_DIRS["E59"] = "hpc_E59"
MAIN_CSV["hpc_E59"] = "forecasts.csv"
SCRIPTS["hpc_E59"] = "e59_forecasting.py"

# E60 (2 Nov 2026): the free 2-D mixture on E33's four slide-15 cells, two cells per directory (N-27).
_E60_DIRS = {f"hpc_E60_{p}": "kernels.csv" for p in ("a", "b")}
OUTPUT_DIRS["E60"] = "hpc_E60_a"
MAIN_CSV.update(_E60_DIRS)
SCRIPTS.update({d: "e60_free_mixture.py" for d in _E60_DIRS})

# E61 (2 Nov 2026): kernels in four directories of up to two chains, the networks in one (N-27).
_E61_DIRS = {**{f"hpc_E61_k_{p}": "kernels.csv" for p in ("gl", "su", "sp", "lv")}, "hpc_E61_nets": "nets.csv"}
OUTPUT_DIRS["E61"] = "hpc_E61_k_gl"
MAIN_CSV.update(_E61_DIRS)
SCRIPTS.update({d: "e61_chain_panel.py" for d in _E61_DIRS})

# E62 (2 Nov 2026): the AR(2) arms in four directories by phi2, wind in one (N-27).
_E62_DIRS = {**{f"hpc_E62_p{i}": "arms.csv" for i in (1, 2, 3, 4)}, "hpc_E62_wind": "wind.csv"}
OUTPUT_DIRS["E62"] = "hpc_E62_p1"
MAIN_CSV.update(_E62_DIRS)
SCRIPTS.update({d: "e62_second_order.py" for d in _E62_DIRS})

# E63 (3 Nov 2026): timings only, one exclusive CPU job and one GPU job; the curves are E65's.
_E63_DIRS = {"hpc_E63": "timing.csv", "hpc_E63_gpu": "timing_gpu.csv"}
OUTPUT_DIRS["E63"] = "hpc_E63"
MAIN_CSV.update(_E63_DIRS)
SCRIPTS.update({d: "e63_compute.py" for d in _E63_DIRS})

# E64 (3 Nov 2026): generation, one directory.
OUTPUT_DIRS["E64"] = "hpc_E64"
MAIN_CSV["hpc_E64"] = "generation.csv"
SCRIPTS["hpc_E64"] = "e64_generation.py"
# E69 (9 Nov 2026): score error at small t, one directory.
OUTPUT_DIRS["E69"] = "hpc_E69"
MAIN_CSV["hpc_E69"] = "small_t.csv"
SCRIPTS["hpc_E69"] = "e69_small_t.py"
# E70-E72 (9 Nov 2026): the stall-fix refits (several directories), several views, small t on the field.
for _d, _csv, _s in (("hpc_E70_lap_em_s0", "kernels.csv", "e56_kernel_families.py"),
                     ("hpc_E70_lap_em_s8", "kernels.csv", "e56_kernel_families.py"),
                     ("hpc_E70_clean_lap_s0", "kernels.csv", "e58_clean_kernel.py"),
                     ("hpc_E70_clean_lap_s8", "kernels.csv", "e58_clean_kernel.py"),
                     ("hpc_E70_clean_T0.3_h1_L32", "kernels.csv", "e58_clean_kernel.py"),
                     ("hpc_E70_clean_T1_iso_L32", "kernels.csv", "e58_clean_kernel.py"),
                     ("hpc_E70_field_em", "kernels.csv", "e55_unet_energy.py")):
    MAIN_CSV[_d] = _csv
    SCRIPTS[_d] = _s
OUTPUT_DIRS["E70"] = "hpc_E70_lap_em_s0"
OUTPUT_DIRS["E71"] = "hpc_E71_n512"
MAIN_CSV["hpc_E71_n512"] = MAIN_CSV["hpc_E71_n128"] = "views.csv"
SCRIPTS["hpc_E71_n512"] = SCRIPTS["hpc_E71_n128"] = "e71_views.py"
OUTPUT_DIRS["E72"] = "hpc_E72"
MAIN_CSV["hpc_E72"] = "small_t_field.csv"
SCRIPTS["hpc_E72"] = "e72_small_t_field.py"
OUTPUT_DIRS["E73"] = "hpc_E73_regime"
MAIN_CSV["hpc_E73_regime"] = "regime.csv"
MAIN_CSV["hpc_E73_real"] = "real.csv"
SCRIPTS["hpc_E73_regime"] = SCRIPTS["hpc_E73_real"] = "e73_real_and_hidden.py"
OUTPUT_DIRS["E74"] = "hpc_E74"
MAIN_CSV["hpc_E74"] = "generation.csv"
SCRIPTS["hpc_E74"] = "e74_generation_hard.py"

# E65 (3 Nov 2026): kernel refits in two directories by seed half, the networks in one (N-27).
_E65_DIRS = {**{f"hpc_E65_k_h{s}": "curves_kernels.csv" for s in (0, 8)}, "hpc_E65_nets": "curves_nets.csv"}
OUTPUT_DIRS["E65"] = "hpc_E65_k_h0"
MAIN_CSV.update(_E65_DIRS)
SCRIPTS.update({d: "e65_selection.py" for d in _E65_DIRS})

# E66 (3 Nov 2026): the learning-rate screen in one directory, the confirmatory fits in two by seed half (N-27).
_E66_DIRS = {"hpc_E66_dev": "screen.csv", **{f"hpc_E66_h{s}": "kernels.csv" for s in (0, 8)}}
OUTPUT_DIRS["E66"] = "hpc_E66_h0"
MAIN_CSV.update(_E66_DIRS)
SCRIPTS.update({d: "e66_bp_dsm.py" for d in _E66_DIRS})

# E67 (3 Nov 2026): the grid check and the timing in their own directories, kernel fits by seed half, the networks in one.
_E67_DIRS = {"hpc_E67_check": "gridcheck.csv", "hpc_E67_timing": "timing.csv",
             **{f"hpc_E67_k_h{s}": "arms.csv" for s in (0, 4)}, "hpc_E67_nets": "nets.csv"}
OUTPUT_DIRS["E67"] = "hpc_E67_k_h0"
MAIN_CSV.update(_E67_DIRS)
SCRIPTS.update({d: "e67_vector_state.py" for d in _E67_DIRS})

# E75 (10 Nov 2026): the grid ablation, one directory (laptop parts) plus the exclusive-node timing.
OUTPUT_DIRS["E75"] = "E75"
MAIN_CSV["E75"] = "oracle.csv"
SCRIPTS["E75"] = "e75_grid_ablation.py"
MAIN_CSV["hpc_E75_timing"] = "timing.csv"
SCRIPTS["hpc_E75_timing"] = "e75_grid_ablation.py"

# E80-E82 (13 Nov 2026, the review experiments): one directory per concurrent job (N-27).
_E80_DIRS = {f"hpc_E80_n{n}": "nets.csv" for n in (2048, 8192, 32768, 131072)}
OUTPUT_DIRS["E80"] = "hpc_E80_n2048"
MAIN_CSV.update(_E80_DIRS)
SCRIPTS.update({d: "e80_nets_at_best.py" for d in _E80_DIRS})
_E81_DIRS = {"hpc_E81_ar2": "arms.csv", "hpc_E81_regime": "regime.csv"}
OUTPUT_DIRS["E81"] = "hpc_E81_ar2"
MAIN_CSV.update(_E81_DIRS)
SCRIPTS.update({d: "e81_bp_residual.py" for d in _E81_DIRS})
_E82_DIRS = {"hpc_E82_check": "gates.csv", "hpc_E82_s0": "arms.csv", "hpc_E82_s4": "arms.csv"}
OUTPUT_DIRS["E82"] = "hpc_E82_s0"
MAIN_CSV.update(_E82_DIRS)
SCRIPTS.update({d: "e82_tree.py" for d in _E82_DIRS})

# E83-E87 (19 Nov 2026, Jerome's review experiments): one directory per concurrent job (N-27).
_E83_DIRS = {f"hpc_E83_h{i}": "arms.csv" for i in (1, 2, 3)}
OUTPUT_DIRS["E83"] = "hpc_E83_h1"
MAIN_CSV.update(_E83_DIRS)
SCRIPTS.update({d: "e83_fgn.py" for d in _E83_DIRS})
# E105 (29 Nov 2026): neural kernels on fGn, one directory per concurrent job (N-27).
_E105_DIRS = {f"hpc_E105_{k}": "arms.csv" for k in ("nk2_a", "nk2_b", "nk2_c", "nk2_d", "nk1_a", "nk1_b", "nk1_c", "nk1_h16", "nk1_h64a", "nk1_h64b", "misc", "base_a", "base_b")}
OUTPUT_DIRS["E105"] = "hpc_E105_nk1_a"
MAIN_CSV.update(_E105_DIRS)
SCRIPTS.update({d: "e105_fgn_kernels.py" for d in _E105_DIRS})
# E107 (1 Dec 2026): window-radius ladder on fGn, one directory per concurrent job (N-27).
_E107_DIRS = {f"hpc_E107_{k}": "arms.csv" for k in ("r16", "r8", "r2", "r1", "check")}
OUTPUT_DIRS["E107"] = "hpc_E107_r16"
MAIN_CSV.update(_E107_DIRS)
SCRIPTS.update({d: "e107_order_ladder.py" for d in _E107_DIRS})
# E107 part B (amended 22 Dec 2026): the three-lag neural kernel nk3_h32, one job, g4.csv next to arms.csv.
MAIN_CSV["hpc_E107_nk3"] = "arms.csv"
SCRIPTS["hpc_E107_nk3"] = "e107_partb_nk3.py"
# E108 (6 Dec 2026): E03's transformer on E83's fGn, for the paper's Figure 7; one job, one directory.
OUTPUT_DIRS["E108"] = "hpc_E108"
MAIN_CSV["hpc_E108"] = "arms.csv"
SCRIPTS["hpc_E108"] = "e108_fgn_transformer.py"
# E109 (9 Dec 2026): generation and length transfer with the paper's models; one directory per job.
_E109_DIRS = {"hpc_E109_synth": "e109.csv", "hpc_E109_real": "e109.csv", "hpc_E109_ala": "e109.csv"}
OUTPUT_DIRS["E109"] = "hpc_E109_synth"
MAIN_CSV.update(_E109_DIRS)
SCRIPTS.update({d: "e109_generation_paper.py" for d in _E109_DIRS})
# E110-E112 (10 Dec 2026): one directory per job (E110 per dataset, E111 per chain, E112 synth/real).
_E110_DIRS = {f"hpc_E110_{d}": "e110.csv" for d in ("laplace", "field", "field_n2048", "hairpin", "calcium", "alanine")}
_E111_DIRS = {f"hpc_E111_{c}": "e111.csv" for c in ("stationary", "drift10", "switch05", "periodic8", "periodic12")}
_E112_DIRS = {f"hpc_E112_{p}": "e112.csv" for p in ("synth", "real")}
OUTPUT_DIRS.update({"E110": "hpc_E110_laplace", "E111": "hpc_E111_stationary", "E112": "hpc_E112_synth"})
for _dirs, _script in ((_E110_DIRS, "e110_long_sequences.py"), (_E111_DIRS, "e111_position_kernels.py"),
                       (_E112_DIRS, "e112_conditional_generation.py")):
    MAIN_CSV.update(_dirs)
    SCRIPTS.update({d: _script for d in _dirs})
# E113 (12 Dec 2026): E30's mixture and MDN refitted with their kernels kept, one job.
OUTPUT_DIRS["E113"] = "hpc_E113"
MAIN_CSV["hpc_E113"] = "kernels.csv"
SCRIPTS["hpc_E113"] = "e113_kernel_shapes.py"
# E114 (12 Dec 2026): memorization on every dataset and proper floors; run locally into outputs/hpc_E114.
OUTPUT_DIRS["E114"] = "hpc_E114"
MAIN_CSV["hpc_E114"] = "e114.csv"
SCRIPTS["hpc_E114"] = "e114_memorization_all.py"
# E115 (12 Dec 2026): the MDN with C chosen on validation data; one directory per job.
_E115_DIRS = {"hpc_E115_laplace": "laplace.csv", "hpc_E115_hairpin": "hairpin.csv", "hpc_E115_calcium": "calcium.csv"}
OUTPUT_DIRS["E115"] = "hpc_E115_laplace"
MAIN_CSV.update(_E115_DIRS)
SCRIPTS.update({d: "e115_mdn_components.py" for d in _E115_DIRS})
# E117-E119 (13 Dec 2026): memorization over training time, Table 1 at d = 128, the fair length test. One directory
# per job (N-27).
_E117_DIRS = {"hpc_E117_laplace": "laplace.csv", "hpc_E117_hairpin": "hairpin.csv"}
_E118_DIRS = {"hpc_E118_synth": "synth.csv", "hpc_E118_hairpin": "hairpin.csv",
              "hpc_E118_calcium_a": "calcium.csv", "hpc_E118_calcium_b": "calcium.csv"}
_E119_DIRS = {"hpc_E119_synth": "e119.csv", "hpc_E119_real": "e119.csv"}
OUTPUT_DIRS.update({"E117": "hpc_E117_laplace", "E118": "hpc_E118_synth", "E119": "hpc_E119_synth"})
for _dirs, _script in ((_E117_DIRS, "e117_memorization_dynamics.py"), (_E118_DIRS, "e118_table1_d128.py"),
                       (_E119_DIRS, "e119_fair_length.py")):
    MAIN_CSV.update(_dirs)
    SCRIPTS.update({d: _script for d in _dirs})
# E120 (15 Dec 2026): E117's memorization cells again, keeping the nearest-neighbour arrays (Jerome's request).
_E120_DIRS = {"hpc_E120_laplace": "laplace.csv", "hpc_E120_hairpin": "hairpin.csv",
              "hpc_E120_dyn_laplace": "laplace_dyn.csv", "hpc_E120_dyn_hairpin_k": "hairpin_dyn.csv",
              "hpc_E120_dyn_hairpin_nets": "hairpin_dyn.csv"}
_E121_DIRS = {"hpc_E121_laplace": "laplace_dyn.csv", "hpc_E121_hairpin_k": "hairpin_dyn.csv",
              "hpc_E121_hairpin_nets": "hairpin_dyn.csv"}
OUTPUT_DIRS["E121"] = "hpc_E121_laplace"
MAIN_CSV.update(_E121_DIRS)
SCRIPTS.update({d: "e120_nn_distributions.py" for d in _E121_DIRS})
_E122_DIRS = {"hpc_E122_laplace_k": "laplace.csv", "hpc_E122_laplace_nets": "laplace.csv",
              "hpc_E122_hairpin_k": "hairpin.csv", "hpc_E122_hairpin_nets": "hairpin.csv"}
OUTPUT_DIRS["E122"] = "hpc_E122_laplace_k"
MAIN_CSV.update(_E122_DIRS)
SCRIPTS.update({d: "e122_sample_split.py" for d in _E122_DIRS})
# E123 (16 Dec 2026): single-molecule FRET of Hsp90 (Zenodo 7273266); one directory per job.
_E123_DIRS = {"hpc_E123_kern": "kernels.csv", "hpc_E123_nets": "nets.csv"}
OUTPUT_DIRS["E123"] = "hpc_E123_kern"
MAIN_CSV.update(_E123_DIRS)
SCRIPTS.update({d: "e123_smfret.py" for d in _E123_DIRS})
# E124 (16 Dec 2026): first-site law when sampling from long-trained laplace kernels (E120's edge collapse).
OUTPUT_DIRS["E124"] = "hpc_E124"
MAIN_CSV["hpc_E124"] = "laplace.csv"
SCRIPTS["hpc_E124"] = "e124_end_prior.py"
MAIN_CSV["hpc_E124_hairpin"] = "hairpin.csv"
SCRIPTS["hpc_E124_hairpin"] = "e124_end_prior.py"
# E127 (16 Dec 2026): fGn near H = 1/2, one directory per job.
_E127_DIRS = {f"hpc_E127_{k}": "arms.csv" for k in ("h035", "h040", "h045", "h055", "h065", "check")}
OUTPUT_DIRS["E127"] = "hpc_E127_h035"
MAIN_CSV.update(_E127_DIRS)
SCRIPTS.update({d: "e127_fgn_near_half.py" for d in _E127_DIRS})
# E126 (16 Dec 2026): Figure 17 for every seed, from E110/E119's saved models.
OUTPUT_DIRS["E126"] = "hpc_E126"
MAIN_CSV["hpc_E126"] = "e126.csv"
SCRIPTS["hpc_E126"] = "e126_generation_seeds.py"
# E125 (16 Dec 2026): Marc's experiment (diffusion vs direct fit), one job and one directory.
_E125_DIRS = {"hpc_E125": "e125.csv"}
OUTPUT_DIRS["E125"] = "hpc_E125"
MAIN_CSV.update(_E125_DIRS)
SCRIPTS.update({d: "e125_marc_hairpin.py" for d in _E125_DIRS})
# E128 (16 Dec 2026): the hairpin at 16 forces: a check job and one job for every cell.
_E128_DIRS = {"hpc_E128_check": "check.csv", "hpc_E128": "e128.csv"}
OUTPUT_DIRS["E128"] = "hpc_E128"
MAIN_CSV.update(_E128_DIRS)
SCRIPTS.update({d: "e128_hairpin_forces.py" for d in _E128_DIRS})
# E100 (amended 16 Dec 2026): kernel plus residual network, one job and one directory.
_E100_DIRS = {"hpc_E100": "e100.csv"}
OUTPUT_DIRS["E100"] = "hpc_E100"
MAIN_CSV.update(_E100_DIRS)
SCRIPTS.update({d: "e100_calcium_residual.py" for d in _E100_DIRS})
# E130 (20 Dec 2026): E93's stalled clean fits and the kernel sampler's first site, one job and one directory
# (all.csv holds every row; clean_laplace, clean_field, mem_laplace, mem_hairpin and gen.csv are its parts).
OUTPUT_DIRS["E130"] = "hpc_E130"
MAIN_CSV["hpc_E130"] = "all.csv"
SCRIPTS["hpc_E130"] = "e130_reruns.py"
# E129 (16 Dec 2026): Marc's comparison on Jerome's benchmarks (fGn near 1/2, calcium), one job and one directory.
_E129_DIRS = {"hpc_E129": "e129.csv"}
OUTPUT_DIRS["E129"] = "hpc_E129"
MAIN_CSV.update(_E129_DIRS)
SCRIPTS.update({d: "e129_marc_benchmarks.py" for d in _E129_DIRS})
# E131-E133 (20 Dec 2026): calcium sampler start, linear global correction, direct vs diffusion fit targets;
# E135-E136 (21 Dec 2026): three fits of the kernel on fGn 0.4-0.6, least-squares linear corrections;
# E137 (21 Dec 2026): other closed-form global correctors (radius ladder, power and Gaussian tails, products);
# E138 (21 Dec 2026): calcium hybrids refitted, generation (n 512) and memorization (n 16);
# E104 (amended 22 Dec 2026): calcium noise-level estimators (synthetic rungs, real neurons, energy refit); E103 (amended
# 22 Dec 2026): vector state per site, ref.csv next to arms.csv;
# one job and one directory each (E133's exact.csv is a part of hpc_E133 next to e133.csv).
for _id, _csv, _script in (("E131", "e131.csv", "e131_calcium_sampler.py"),
                           ("E132", "e132.csv", "e132_linear_correction.py"),
                           ("E133", "e133.csv", "e133_fit_targets.py"),
                           ("E135", "e135.csv", "e135_three_fits.py"),
                           ("E136", "e136.csv", "e136_least_squares_correction.py"),
                           ("E137", "e137.csv", "e137_global_correctors.py"),
                           ("E138", "e138.csv", "e138_calcium_hybrid_gen_mem.py"),
                           ("E104", "e104.csv", "e104_sigma_estimator.py"),
                           ("E103", "arms.csv", "e103_dim_scaling.py"),
                           ("E102", "arms.csv", "e102_order_scaling.py"),
                           ("E101", "synth.csv", "e101_latent_two_state.py")):
    OUTPUT_DIRS[_id] = f"hpc_{_id}"
    MAIN_CSV[f"hpc_{_id}"] = _csv
    SCRIPTS[f"hpc_{_id}"] = _script
# E145 (26 Dec 2026): Figure 5's networks with seeded, averaged weights: the fits, and an independent check job.
_E145_DIRS = {"hpc_E145": "nets.csv", "hpc_E145_check": "check.csv"}
OUTPUT_DIRS["E145"] = "hpc_E145"
MAIN_CSV.update(_E145_DIRS)
SCRIPTS.update({d: "e145_fgn_nets_at_best.py" for d in _E145_DIRS})
# E146 (26 Dec 2026): the hairpin, calcium, hybrid and memorization networks with averaged weights; one folder per part.
_E146_DIRS = {"hpc_E146_nets": "nets.csv", "hpc_E146_hybrid": "hybrid.csv", "hpc_E146_memo": "memo.csv", "hpc_E146_check": "check.csv"}
OUTPUT_DIRS["E146"] = "hpc_E146_nets"
MAIN_CSV.update(_E146_DIRS)
SCRIPTS.update({d: "e146_nets_averaged.py" for d in _E146_DIRS})
# E147 (26 Dec 2026): every network of the paper, sizes and learning rates chosen on validation, trained in stacks on a GPU.
# hpc_E147x (29 Dec 2026): the budget rule's points, trained four times longer.
OUTPUT_DIRS["E147"] = "hpc_E147"
MAIN_CSV.update({"hpc_E147": "nets.csv", "hpc_E147x": "nets.csv"})
SCRIPTS.update({d: "e147_paper_nets.py" for d in ("hpc_E147", "hpc_E147x")})
# E148 (26 Dec 2026): longer sequences, generation, gaps and forecasts with E147's chosen networks; nothing is trained.
OUTPUT_DIRS["E148"] = "hpc_E148"
MAIN_CSV["hpc_E148"] = "dsm.csv"
SCRIPTS["hpc_E148"] = "e148_paper_length_gen.py"
# E149 (26 Dec 2026): seconds per update of E147's networks, of an EM iteration and of BP, on one CPU thread.
OUTPUT_DIRS["E149"] = "hpc_E149"
MAIN_CSV["hpc_E149"] = "timing.csv"
SCRIPTS["hpc_E149"] = "e149_net_timing.py"
# E150 (26 Dec 2026): the nearest-neighbour divergence at every checkpoint, networks with averaged weights.
OUTPUT_DIRS["E150"] = "hpc_E150"
MAIN_CSV["hpc_E150"] = "memo.csv"
SCRIPTS["hpc_E150"] = "e150_memorization_averaged.py"
# E151 (26 Dec 2026): near-copies at the selected checkpoint, E147's networks.
OUTPUT_DIRS["E151"] = "hpc_E151"
MAIN_CSV["hpc_E151"] = "copies.csv"
SCRIPTS["hpc_E151"] = "e151_copies_selected.py"
# E152 (26 Dec 2026): the EM and clean-data kernels, refitted without the stall and past their caps; one CSV per part.
OUTPUT_DIRS["E152"] = "hpc_E152"
MAIN_CSV["hpc_E152"] = "main.csv"
SCRIPTS["hpc_E152"] = "e152_em_kernels.py"
# E153 (26 Dec 2026): the alanine kernel with 4,000, 16,000 and 64,000 steps.
OUTPUT_DIRS["E153"] = "hpc_E153"
MAIN_CSV["hpc_E153"] = "fits.csv"
SCRIPTS["hpc_E153"] = "e153_alanine_budget.py"
# E154 (27 Dec 2026): the kernel's curves and samples on longer sequences, generation, gaps and forecasts, with E152's and
# E153's kernels.
OUTPUT_DIRS["E154"] = "hpc_E154"
MAIN_CSV["hpc_E154"] = "dsm.csv"
SCRIPTS["hpc_E154"] = "e154_kernel_figures.py"
# E155 (27 Dec 2026): one general correction of the kernel from the data's autocorrelation, on every data set.
OUTPUT_DIRS["E155"] = "hpc_E155"
MAIN_CSV["hpc_E155"] = "fgn.csv"
SCRIPTS["hpc_E155"] = "e155_autocorr_correction.py"
OUTPUT_DIRS["E120"] = "hpc_E120_laplace"
MAIN_CSV.update(_E120_DIRS)
SCRIPTS.update({d: "e120_nn_distributions.py" for d in _E120_DIRS})
_E84_DIRS = {"hpc_E84_check": "check.csv", "hpc_E84_kern_a": "kernels.csv", "hpc_E84_kern_b": "kernels.csv",
             "hpc_E84_nets": "nets.csv",
             "hpc_E84_kern_a_small": "kernels.csv", "hpc_E84_kern_b_small": "kernels.csv"}
OUTPUT_DIRS["E84"] = "hpc_E84_kern_a"
MAIN_CSV.update(_E84_DIRS)
SCRIPTS.update({d: "e84_calcium.py" for d in _E84_DIRS})
OUTPUT_DIRS["E85"] = "hpc_E85"
MAIN_CSV["hpc_E85"] = "nets.csv"
SCRIPTS["hpc_E85"] = "e85_field_nets.py"
_E86_DIRS = {"hpc_E86_n8192": "capacity.csv", "hpc_E86_n32768": "capacity.csv"}
OUTPUT_DIRS["E86"] = "hpc_E86_n8192"
MAIN_CSV.update(_E86_DIRS)
SCRIPTS.update({d: "e86_em_large_n.py" for d in _E86_DIRS})
_E87_DIRS = {"hpc_E87_s0": "curves.csv", "hpc_E87_s4": "curves.csv"}
OUTPUT_DIRS["E87"] = "hpc_E87_s0"
MAIN_CSV.update(_E87_DIRS)
SCRIPTS.update({d: "e87_net_losses.py" for d in _E87_DIRS})
# E88-E91 (20 Nov 2026): real calcium imaging, EM budget at n = 8192, stalled clean fits (E89 is a rescoring, no run dir).
_E88_DIRS = {"hpc_E88_check2": "check.csv", "hpc_E88_base2": "baselines.csv", "hpc_E88_kern_a2": "kernels.csv",
             "hpc_E88_kern_b2": "kernels.csv", "hpc_E88_nets2": "nets.csv"}      # amendment 2: the *2 directories
OUTPUT_DIRS["E88"] = "hpc_E88_kern_a2"
MAIN_CSV.update(_E88_DIRS)
SCRIPTS.update({d: "e88_spikefinder.py" for d in _E88_DIRS})
OUTPUT_DIRS["E89"] = "E89"
MAIN_CSV["E89"] = "dsm.csv"
SCRIPTS["E89"] = "../tools/core/e89_dsm_rescore.py"
_E92_DIRS = {"hpc_E92_laplace": "memorization.csv", "hpc_E92_field": "memorization.csv"}
OUTPUT_DIRS["E92"] = "hpc_E92_laplace"
MAIN_CSV.update(_E92_DIRS)
SCRIPTS.update({d: "e92_memorization.py" for d in _E92_DIRS})
_E94_DIRS = {f"hpc_E94_s{s}": "rows.csv" for s in range(16)}   # one directory per seed (hpc/seeds_submit.sh)
OUTPUT_DIRS["E94"] = "hpc_E94_s0"
MAIN_CSV.update(_E94_DIRS)
SCRIPTS.update({d: "e94_dsm_curves.py" for d in _E94_DIRS})
OUTPUT_DIRS["E90"] = "hpc_E90_n8192"
MAIN_CSV["hpc_E90_n8192"] = "capacity.csv"
SCRIPTS["hpc_E90_n8192"] = "e86_em_large_n.py"
OUTPUT_DIRS["E91"] = "hpc_E91_r0"
MAIN_CSV["hpc_E91_r0"] = "kernels.csv"
SCRIPTS["hpc_E91_r0"] = "e58_clean_kernel.py"
# E68 (7 Nov 2026): one directory per non-stationary cell, every arm of that cell in it (N-27).
_E68_DIRS = {**{f"hpc_E68_{c}": "arms.csv" for c in ("stationary", "drift05", "drift10", "switch025", "switch05")},
             "hpc_E68_timing": "timing.csv"}
OUTPUT_DIRS["E68"] = "hpc_E68_stationary"
MAIN_CSV.update(_E68_DIRS)
SCRIPTS.update({d: "e68_nonstationary.py" for d in _E68_DIRS})


def inspect(out_id: str) -> dict:
    """Provenance of one output directory; `dirty` lists only uncommitted files ON THE CODE PATH
    (the static import closure of the experiment script, tools/provenance_gate.import_closure)."""
    sys.path.insert(0, str(ROOT / "tools"))
    from provenance_gate import code_path_dirty, import_closure
    d = ROOT / "outputs" / out_id
    rec = {"dir": str(d.relative_to(ROOT)), "exists": d.exists(), "params": [], "commits": set(), "dirty": [], "config_hash": set(), "rows": None, "unmapped": False}
    if not d.exists():
        return rec
    closure = import_closure(ROOT / "experiments" / SCRIPTS.get(out_id, ""), ROOT) if out_id in SCRIPTS else set()
    params = []
    for p in sorted(d.glob("params_*.json")):
        j = json.loads(p.read_text())
        params.append((p, j))
        rec["params"].append(p.name)
        if j.get("git_commit"):
            rec["commits"].add(j["git_commit"][:7])
        if j.get("resolved_config_hash"):
            rec["config_hash"].add(j["resolved_config_hash"])
    hits = code_path_dirty(params, closure)
    rec["dirty"] = [f"{k}: {v}" for k, v in hits.items()]
    # `MAIN_CSV.get(out_id, "")` used to be interpolated straight into `d / ...`, and an
    # id absent from the map gave `d / "" == d`: a DIRECTORY, which exists(), so the row
    # count raised IsADirectoryError and took the whole --check gate down with it. That is
    # how E22..E27 came to be registered but never gated -- the crash looked like a bug in
    # the tool rather than a missing map entry. An unmapped id is now reported as such.
    name = MAIN_CSV.get(out_id)
    if not name:
        rec["unmapped"] = True
    else:
        csv = d / name
        if csv.is_file():
            rec["rows"] = sum(1 for _ in open(csv)) - 1
    return rec


# ------------------------------------------------------------------------------------------------ the index
INDEX = ROOT / "docs" / "REGISTRY_INDEX.md"
_DATE = r"(?:\d{4}-\d{2}-\d{2}|\d{1,2} [A-Z][a-z]{2} \d{4})"
_READ_EVENT = re.compile(rf"\bREAD\b|\bread (?:{_DATE}|the same)")      # "before E56 was read" is not a read of this entry
_READ_UP = re.compile(rf"\bREAD\b(?: {_DATE})?")
_READ_LOW = re.compile(rf"\bread (?:{_DATE}|the same \w+)(?: \([^()]*\))?:")
_BRACKET = re.compile(r"\s*\(((?:[^()]|\([^()]*\))*)\)")
_OUTCOME_KEY = re.compile(r"(?:outcome|read|reading)(?:_|$)")      # outcome, outcome_fixed_h, read_2026-11-21, reading_x
_LABEL = re.compile(r"[PGR]\d")                                      # a prediction, a gate or a registered result
_VERDICT = re.compile(r"(?:CONFIRMED|FALSIFIED|PASSED|PASS|FAILED|FAIL|VOID|PARTLY|MIXED|UNRESOLVED|INCONCLUSIVE|HALF|NOT"
                      r"|confirmed|falsified)\b(?:,? [A-Z][A-Z-]+\b)*")


def id_key(eid: str) -> tuple:
    """E2 < E20 < E100; suffixes (E02a_v1, E13x) after their number."""
    m = re.match(r"E(\d+)(.*)", eid)
    return (int(m.group(1)), m.group(2)) if m else (10 ** 9, eid)


def _outcomes(entry: dict) -> list:
    """The fields an entry gains when it is read, in order: outcome, outcome_<part>, read_<date>, reading_<part>."""
    return [v for k, v in entry.items() if _OUTCOME_KEY.match(k)]


def stage(entry: dict) -> str:
    """The furthest step an entry records: registered, run, frozen, read (or withdrawn)."""
    s = str(entry.get("status", ""))
    if re.search(r"\bWITHDRAWN\b", s):
        return "withdrawn"
    if _READ_EVENT.search(s) or _outcomes(entry):
        return "read"
    if re.search(r"\bFROZEN\b", s) or entry.get("frozen_outputs"):
        return "frozen"
    if re.search(r"\b(?:SUBMITTED|RESUBMITTED|RUN|RUNNING)\b", s):
        return "run"
    return "registered"


def _clauses(text: str) -> str:
    """The first clause, then every following clause that names a prediction or a gate (P1, G2, ...), to the end of
    the sentence."""
    out = []
    for c in (x.strip() for x in text.split(";")):
        if out and not re.search(r"\b[PG]\d", c):
            break
        head, *rest = re.split(r"(?<=[^\s.])\.\s+(?=[A-Z])", c, maxsplit=1)
        if head:
            out.append(head)
        if rest:
            break
    return "; ".join(out)


def verdict(status: str) -> str:
    """The verdict a status records when the experiment was read: the bracket after READ <date>, or the clauses after
    its colon (also for the older form 'read <date>: ...'); empty if the status records none."""
    m = _READ_UP.search(status)
    if m:
        rest = status[m.end():]
        b = _BRACKET.match(rest)
        if b:
            return b.group(1).strip()
        if rest.startswith(":"):
            return _clauses(rest[1:])
    m = _READ_LOW.search(status)
    return _clauses(status[m.end():]) if m else ""


def _span(labels: list) -> str:
    """P1 P2 P3 P5 -> P1-P3 P5: three or more consecutive labels of one kind become a range."""
    out: list = []
    for lab in labels:
        m = re.fullmatch(r"([PGR])(\d+)", lab)
        run = out[-1] if out and isinstance(out[-1], list) else None
        if m and run and run[-1][0] == m.group(1) and run[-1][1] + 1 == int(m.group(2)):
            run.append((m.group(1), int(m.group(2))))
        else:
            out.append([(m.group(1), int(m.group(2)))] if m else lab)
    words = []
    for o in out:
        if isinstance(o, str):
            words.append(o)
        elif len(o) >= 3:
            words.append(f"{o[0][0]}{o[0][1]}-{o[-1][0]}{o[-1][1]}")
        else:
            words.extend(f"{k}{n}" for k, n in o)
    return " ".join(words)


def outcome_verdict(entry: dict) -> str:
    """The verdict an entry's outcome fields record: the capitalised verdict each prediction (P1), gate (G1, gate) or
    registered result (R1) starts with, quoted, grouped by verdict. Empty unless it reads off unambiguously: no label read
    twice or split into parts, and a verdict word at the start of at least one."""
    found: dict = {}
    for field in _outcomes(entry):
        if not isinstance(field, dict):
            continue
        nested = field.get("verdicts") if isinstance(field.get("verdicts"), dict) else {}
        for label, text in [*field.items(), *nested.items()]:
            if label != "gate" and not _LABEL.match(label):
                continue
            if label in found or not (label == "gate" or re.fullmatch(r"[PGR]\d+[a-z]?", label)):
                return ""
            m = _VERDICT.match(text.strip()) if isinstance(text, str) else None
            found[label] = m.group(0).upper() if m else ""
    if not found:
        o = entry.get("outcome")
        m = _VERDICT.match(o.strip()) if isinstance(o, str) else None
        return m.group(0).upper() if m else ""
    groups: dict = {}
    for label, v in found.items():
        if v:
            groups.setdefault(v, []).append(label)
    return "; ".join(f"{_span(labels)} {v}" for v, labels in groups.items())


def index_row(eid: str, entry: dict) -> str:
    script = re.split(r"[\s,]", str(entry.get("script", "")).strip())[0]
    v = (verdict(str(entry.get("status", ""))) or outcome_verdict(entry)).replace("|", r"\|")
    return f"| [{eid}](../experiments/registry/{eid}.json) | `{script}` | {stage(entry)} | {v} |"


def index_markdown() -> str:
    entries = [(p.stem, json.loads(p.read_text())) for p in sorted(REG.glob("E*.json"), key=lambda p: id_key(p.stem))]
    counts = {s: sum(stage(e) == s for _, e in entries) for s in ("registered", "run", "frozen", "read", "withdrawn")}
    head = ["# Every registered experiment", "",
            "Generated by `python tools/registry.py --index` from `experiments/registry/*.json`; do not edit by hand. Each",
            "entry there holds the hypothesis, the predictions written before the run, the hashes of the frozen outputs and",
            "the outcome.", "",
            "Stage is the furthest step an entry records: `registered` (written, not yet run), `run`, `frozen` (outputs",
            "hashed; `make check` verifies them) or `read` (outcome recorded). The verdict is quoted from the entry: its",
            "status, or else the leading word of each prediction (P), gate (G) or result (R) in its outcome. An empty",
            "verdict does not read off cleanly; the entry has the full outcome.", "",
            f"{len(entries)} entries: " + ", ".join(f"{n} {s}" for s, n in counts.items() if n) + ".", "",
            "| id | script | stage | verdict |", "|---|---|---|---|"]
    return "\n".join(head + [index_row(eid, e) for eid, e in entries]) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--sync", action="store_true"); ap.add_argument("--check", action="store_true")
    ap.add_argument("--index", action="store_true", help=f"write {INDEX.relative_to(ROOT)} and stop")
    args = ap.parse_args()
    if args.index:
        INDEX.write_text(index_markdown())
        print(f"wrote {INDEX.relative_to(ROOT)}")
        return 0
    ids = sorted(p.stem for p in REG.glob("*.json"))
    report = {}
    for i in ids:
        out_id = OUTPUT_DIRS.get(i, i)
        rec = inspect(out_id)
        if i == "E02":
            rec_b = inspect("E02b"); report["E02b"] = rec_b
        report[i if i != "E02" else "E02a"] = rec
    bad = 0
    for i, rec in report.items():
        line = f"{i:5s} {rec['dir']:16s} exists={rec['exists']} params={len(rec['params'])} rows={rec['rows']} commits={sorted(rec['commits'])} dirty={'yes' if rec['dirty'] else 'no'}"
        print(line)
        if rec["exists"] and rec["rows"] and (rec["dirty"] or not rec["commits"]):
            bad += 1
    if args.sync and DOC.exists():
        txt = DOC.read_text()
        for i, rec in report.items():
            if not rec["exists"] or not rec["commits"]:
                continue
            commit = ",".join(sorted(rec["commits"])) + (" (dirty)" if rec["dirty"] else "")
            txt = re.sub(rf"(\| {re.escape(i)} \|[^\n]*\| )[^|\n]*(\|\s*)$", lambda m: f"{m.group(1)}`{commit}` {m.group(2)}", txt, flags=re.M)
        DOC.write_text(txt); print("registry document synced")
    if args.check:
        from freeze import check as freeze_check
        bad += freeze_check()
    if args.check and bad:
        print(f"{bad} problem(s): registered output(s) without clean provenance or frozen outputs that changed"); return 1
    return 0


# E93-E95 (22 Nov 2026): standalone drivers, one folder per seed merged by tools/core/merge_seed_dirs.py into rows.csv.
_E93_DIRS = {f"hpc_E93_{c}_d{d}": "rows.csv" for c in ("field", "laplace") for d in (16, 32, 64, 128)}
_E93_DIRS.update({"hpc_E93_field_d32_n32768": "rows.csv", "hpc_E93_laplace_d32_n32768": "rows.csv"})
OUTPUT_DIRS["E93"] = "hpc_E93_field_d32"
MAIN_CSV.update(_E93_DIRS)
SCRIPTS.update({d: "e93_alpha_scaling.py" for d in _E93_DIRS})
_E94_DIRS = {"hpc_E94_curves": "rows.csv"}
OUTPUT_DIRS["E94"] = "hpc_E94_curves"
MAIN_CSV.update(_E94_DIRS)
SCRIPTS.update({d: "e94_dsm_curves.py" for d in _E94_DIRS})
_E95_DIRS = {f"hpc_E95_{c}": "rows.csv" for c in ("T0.3_h1_L32", "T0.5_iso_L32", "T1_iso_L32", "T2_iso_L32")}
OUTPUT_DIRS["E95"] = "hpc_E95_T0.3_h1_L32"
MAIN_CSV.update(_E95_DIRS)
SCRIPTS.update({d: "e95_field_table.py" for d in _E95_DIRS})
# E96 (25 Nov 2026): real calcium, the paper's model set at n = 16-512; one directory per job (N-27).
_E96_DIRS = {"hpc_E96_kern_a": "kernels.csv", "hpc_E96_kern_b": "kernels.csv", "hpc_E96_nets": "nets.csv",
             "hpc_E96_ref": "ref.csv"}
OUTPUT_DIRS["E96"] = "hpc_E96_kern_a"
MAIN_CSV.update(_E96_DIRS)
SCRIPTS.update({d: "e96_spikefinder_arms.py" for d in _E96_DIRS})
# E97 (25 Nov 2026): the pair-state kernel on real calcium; one directory per job.
_E97_DIRS = {f"hpc_E97_kern_{x}": "kernels.csv" for x in ("a", "b", "c", "rerun")}
OUTPUT_DIRS["E97"] = "hpc_E97_kern_a"
MAIN_CSV.update(_E97_DIRS)
SCRIPTS.update({d: "e97_spikefinder_pair.py" for d in _E97_DIRS})
# E99 (30 Nov 2026): the synthetic-calcium ladder; one directory per job (N-27). The oracle's npz bundles stay on the cluster.
_E99_RUNGS = ("R0", "R1", "R2", "R4", "R5")
_E99_DIRS = {"hpc_E99_oracle": "oracle.csv", "hpc_E99_check": "check.csv",
             **{f"hpc_E99_kern_{r}": "kernels.csv" for r in _E99_RUNGS}, **{f"hpc_E99_nets_{r}": "nets.csv" for r in _E99_RUNGS}}
OUTPUT_DIRS["E99"] = "hpc_E99_kern_R0"
MAIN_CSV.update(_E99_DIRS)
SCRIPTS.update({d: "e99_calcium_ladder.py" for d in _E99_DIRS})
# E98 (26 Nov 2026): the DNA hairpin extension; one directory per job.
_E98_DIRS = {"hpc_E98_kern": "kernels.csv", "hpc_E98_nets": "nets.csv"}
OUTPUT_DIRS["E98"] = "hpc_E98_kern"
MAIN_CSV.update(_E98_DIRS)
SCRIPTS.update({d: "e98_hairpin.py" for d in _E98_DIRS})
# E106 (1 Dec 2026): first-order chains as latent video; one directory per job (N-27).
_E106_DIRS = {"hpc_E106_prep": "oracle.csv", "hpc_E106_kern_1d": "kernels.csv", "hpc_E106_kern_2d": "kernels.csv",
              "hpc_E106_tfm": "nets.csv", "hpc_E106_unet_a": "nets.csv", "hpc_E106_unet_b": "nets.csv"}
OUTPUT_DIRS["E106"] = "hpc_E106_kern_1d"
MAIN_CSV.update(_E106_DIRS)
SCRIPTS.update({d: "e106_real_chains.py" for d in _E106_DIRS})


if __name__ == "__main__":
    sys.exit(main())
