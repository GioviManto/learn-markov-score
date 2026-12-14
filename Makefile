# Clone -> install -> test -> check the evidence -> regenerate the paper figures. Documented in README.md.
PY ?= .venv/bin/python
PIP ?= .venv/bin/pip
OMP ?= 4

.PHONY: install test test-fast check figures paper-figures status clean

install:
	python3 -m venv .venv && $(PIP) install --upgrade pip && $(PIP) install -e ".[dev]"

test:            ## full suite (~10 min on an M1)
	OMP_NUM_THREADS=$(OMP) $(PY) -m pytest -q -p no:cacheprovider

test-fast:       ## the subset CI runs on every push (~1 min)
	OMP_NUM_THREADS=$(OMP) $(PY) -m pytest -q -p no:cacheprovider -m "not slow" \
	  tests/test_bp_minimal.py tests/test_bp_mixture.py tests/test_em_bp.py tests/test_fisher_bruteforce.py \
	  tests/test_gaussian_bp_equivalence.py tests/test_gaussian_precision_score.py \
	  tests/test_message_normalization.py tests/test_recursion_agreement.py \
	  tests/test_score_mean_error_identity.py tests/test_shape_kernel.py tests/test_stationary.py \
	  tests/test_protocols.py tests/test_frozen_config_is_read.py tests/test_audit_fixes.py tests/test_registry_index.py \
	  tests/test_theory_hermite.py tests/test_oracles.py

check:           ## the evidence ledger: every frozen output matches its hash, every registry entry is consistent
	$(PY) tools/freeze.py --check
	$(PY) tools/registry.py --check

figures:         ## regenerate the working paper's figures (two-column layout) into reports/paper-figures/twocol
	OMP_NUM_THREADS=$(OMP) $(PY) tools/paper_figs/make_paper_figures.py --layout twocol --font times

# The figures draft.tex includes, in its notation (n samples, d sites, axes in t/T). Inputs: outputs/ and, for
# fig_applications_v4 only, the raw data under $$MSD_DATA_EXTERNAL (docs/PAPER_FIGURES.md says where to get it).
# Since 14 Dec 2026 the paper's one table is typed in draft.tex; the scripts of earlier tables (tools/paper_figs/tab_*.py)
# still run on their own.
PAPER_FIGS = fig_summary_v9 fig_locality fig_em_loop fig_results_all fig_nonmarkov_fgn_dsm fig_applications_v4 \
             fig_closure_cost fig_factor_graph fig_routes fig_kernels_v8 fig_clean_vs_em_e93 fig_wall_dsm \
             fig_other_laplace fig_other_real fig_length_dsm fig_d128 fig_generation fig_forecast_v7 fig_memorization_v5

paper-figures:   ## exactly the figures of draft.tex, into reports/paper-figures/twocol (docs/PAPER_FIGURES.md)
	MSD_NSYM=n MSD_TIME=t/T OMP_NUM_THREADS=$(OMP) $(PY) tools/paper_figs/make_paper_figures.py --layout twocol --font times $(PAPER_FIGS)

status:          ## what is frozen, what is not
	$(PY) tools/freeze.py --status

clean:
	rm -rf outputs/scratch .pytest_cache .ruff_cache
	find . -name __pycache__ -not -path "./.venv/*" -prune -exec rm -rf {} +
