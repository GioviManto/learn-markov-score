#!/usr/bin/env bash
# Submit one registered experiment (or a chained set) to SLURM on the Bocconi HPC.
#
#   hpc/icml_submit.sh e02a                     # capacity, protocol v2
#   hpc/icml_submit.sh e03-screen               # then: e03-confirm --after <jobid>, e03-matched, e03-length
#   hpc/icml_submit.sh e06 | e02b | e08 | e09 | e04 | e05
#   hpc/icml_submit.sh all                      # everything, with the dependencies wired
#
# Env (from hpc/.last_deploy.env, written by icml_deploy.sh) plus optional
#   MSD_HPC_PARTITION  (default: first non-GPU partition sinfo lists)
#   MSD_HPC_CPUS       (default 32)   MSD_HPC_MEM (default 64G)   MSD_HPC_TIME (default 12:00:00)
#   MSD_HPC_QOS        (optional; `stud` for the student partition)
# Every job: one node, --workers = $SLURM_CPUS_PER_TASK, single-threaded BLAS, outputs under
# $MSD_OUT/<E>/ (outside the source tree), logs under $MSD_HPC_ROOT/logs/. Resumable: a
# resubmitted job skips the cells whose files exist (experiments/common.py: run_cells).
set -euo pipefail
cd "$(dirname "$0")/.."
# MSD_DEPLOY_ENV=hpc/.deploy_<shortsha>.env resubmits into an OLDER deployment (a resumed run
# must land in the output directory its finished cells already live in); default = newest.
DEPLOY_ENV=${MSD_DEPLOY_ENV:-hpc/.last_deploy.env}
[[ -f "$DEPLOY_ENV" ]] || { echo "run hpc/icml_deploy.sh first (no $DEPLOY_ENV)" >&2; exit 2; }
source "$DEPLOY_ENV"
CPUS=${MSD_HPC_CPUS:-32}; MEM=${MSD_HPC_MEM:-64G}; TIME=${MSD_HPC_TIME:-12:00:00}
# Optional: MSD_HPC_WORKERS caps --workers below the cpu count (memory-bound cells; GPU jobs),
# MSD_HPC_GRES adds a --gres line (e.g. gpu:4g.40gb:1), MSD_HPC_VENV picks another venv under
# $MSD_HPC_ROOT (default venv; venv-cuda carries the CUDA torch build for the GPU partitions).
WORKERS_CAP=${MSD_HPC_WORKERS:-}; GRES=${MSD_HPC_GRES:-}; VENV=${MSD_HPC_VENV:-venv}
# MSD_HPC_THREADS sets the BLAS/OMP thread count inside the job. Default 1, which is right
# for the cell-parallel drivers (one thread per worker, no oversubscription). E24 is the
# exception: it measures wall-clock, so it must be told how many threads it is allowed and
# must record that -- a timing at an unstated thread count is not a reproducible number.
THREADS=${MSD_HPC_THREADS:-1}
# MSD_HPC_SERIAL_CPUS: cpus for a driver that declares no --workers (default 4).
# E24 is the case that needs it: it is deliberately serial because it measures
# wall-clock, and it still wants a node with enough cores to be realistic.
SERIAL_CPUS=${MSD_HPC_SERIAL_CPUS:-4}
AFTER=""; WHAT=${1:-}; shift || true
while [[ $# -gt 0 ]]; do case "$1" in --after) AFTER="$2"; shift 2;; *) echo "unknown arg $1" >&2; exit 2;; esac; done
[[ -n "$WHAT" ]] || { echo "usage: $0 <e47b-s0|e47b-s4|e47-time|e48-s0|e48-s4|e48-s8|e48-s12|e49-s0|e49-s4|e44-s0|e44-s4|e43a-s0|e43a-s4|e43a-s8|e43a-s12|e43b-s0|e43b-s4|e46-s0|e46-s8|e41-s0|e41-s2|e41-s4|e41-s6|e42-s0|e42-s4|e42-s8|e42-s12|e38-memory|e35x-s0|e35x-s8|e36x-s0|e36x-s8|e32|e33-q-s0..s12|e34-clean|e34-physics|e33-oracles|e33-k-s0..s12|e33-screen|e33-nets-s0|e33-nets-s8|e23|e24c-capacity|e26|e22c|e24c-cpu|e24c-gpu|e25-s0|e25-s4|e25-s8|e25-s12|e24-cpu|e24-gpu|e06c|e07b|e07c|e11b|e12b|e14|e14-seeds|e14b-screen|e14b-confirm|e13x|e02a|e02b|e03-screen|e03-confirm|e03-matched|e03-length|e06|e06b|e08|e09|e04|e05|all> [--after JOBID]" >&2; exit 2; }

partition() {
  if [[ -n "${MSD_HPC_PARTITION:-}" ]]; then echo "$MSD_HPC_PARTITION"; return; fi
  ssh -o BatchMode=yes "$MSD_HPC_HOST" 'sinfo -h -o "%P" | sed "s/\*//" | grep -v -i gpu | head -1'
}
PART=$(partition); [[ -n "$PART" ]] || { echo "no partition found; set MSD_HPC_PARTITION" >&2; exit 2; }
# SLURM does not expand $HOME inside #SBATCH directives: resolve the remote home once and use absolute paths
RHOME=$(ssh -o BatchMode=yes "$MSD_HPC_HOST" 'echo $HOME'); [[ -n "$RHOME" ]] || { echo "cannot resolve remote HOME" >&2; exit 2; }

# name -> "script args" (relative to experiments/); {OUT} is replaced by the remote outputs dir
DEFAULT_E147='{OUT}/E147'                                   # e148 reads E147's networks here unless MSD_E147_DIR is set
cmd_for() {
  case "$1" in
    e02a)        echo "e02_capacity.py --only capacity --output-dir {OUT}/E02a";;
    e02b)        echo "e02_capacity.py --only family --output-dir {OUT}/E02b";;
    e03-screen)  echo "e03_baselines.py --only screen --output-dir {OUT}/E03";;
    e03-confirm) echo "e03_baselines.py --only confirm --set winners=\"'auto:{OUT}/E03/screening.csv'\" --output-dir {OUT}/E03";;
    e03-matched) echo "e03_baselines.py --only matched --set winners=\"'auto:{OUT}/E03/screening.csv'\" --output-dir {OUT}/E03";;
    e03-length)  echo "e03_baselines.py --only length --set winners=\"'auto:{OUT}/E03/screening.csv'\" --output-dir {OUT}/E03";;
    e06)         echo "e06_learning_through_noise.py --output-dir {OUT}/E06";;
    e06b)        echo "e06_learning_through_noise.py --set rho=0.5 --set n_chains=2048 --set levels=\"(0.3, 0.45, 0.6, 0.75, 0.9, 1.05, 1.2, 1.4)\" --output-dir {OUT}/E06b";;
    e08)         echo "e08_misspecification.py --output-dir {OUT}/E08";;
    e09)         echo "e09_capacity_floor.py --output-dir {OUT}/E09";;
    e11)         echo "e11_grid_validation.py --output-dir {OUT}/E11";;
    e13)         echo "e13_regime_sweep.py --output-dir {OUT}/E13";;
    e12)         echo "e12_sample_complexity.py --output-dir {OUT}/E12";;
    # --- budget and quadrature controls, and the regime robustness of the headline (18 Sep) ---
    e06c)        echo "e06_learning_through_noise.py --set em_checkpoints=\"(10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800, 1200, 1600, 2200, 3000, 4000, 6000, 8000)\" --output-dir {OUT}/E06c";;
    e07b)        echo "e07_phase_diagram.py --set grid_size=801 --set half_width=12.0 --output-dir {OUT}/E07b";;
    e07c)        echo "e07_phase_diagram.py --set grid_size=1601 --set half_width=16.0 --output-dir {OUT}/E07c";;
    e11b)        echo "e11_grid_validation.py --set lengths=\"(64, 128)\" --output-dir {OUT}/E11b";;
    e12b)        echo "e12_sample_complexity.py --set levels=\"(0.6, 0.7, 0.8, 0.9, 1.0)\" --set seeds=\"(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)\" --set em_checkpoints=\"(10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800, 1200, 1600, 2200, 3000, 4000, 6000, 8000)\" --output-dir {OUT}/E12b";;
    e14-screen)  echo "e14_regime_baselines.py --only screen --output-dir {OUT}/E14";;
    e14-confirm) echo "e14_regime_baselines.py --only confirm --set winners=\"'auto:{OUT}/E14/screening.csv'\" --output-dir {OUT}/E14";;
    # --- 21 Sep: the protocol's sixteen seeds for the regime comparisons, and the bimodal member ---
    e14-seeds)   echo "e14_regime_baselines.py --only confirm --set seeds=\"(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)\" --set winners=\"'auto:{OUT}/E14/screening.csv'\" --output-dir {OUT}/E14";;
    e14b-screen) echo "e14_regime_baselines.py --only screen --set family=\"'bimodal'\" --set rhos=\"(0.85,)\" --set lengths=\"(32,)\" --output-dir {OUT}/E14b";;
    e14b-confirm) echo "e14_regime_baselines.py --only confirm --set family=\"'bimodal'\" --set rhos=\"(0.85,)\" --set lengths=\"(32,)\" --set seeds=\"(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)\" --set winners=\"'auto:{OUT}/E14b/screening.csv'\" --output-dir {OUT}/E14b";;
    e13x)        echo "e13_regime_sweep.py --set seeds=\"(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)\" --output-dir {OUT}/E13x";;
    e10)         echo "e10_capacity_evidence.py --set em_source=\"'{OUT}/E02a/capacity.csv'\" --output-dir {OUT}/E10";;
    e04)         echo "e04_refinement.py --set em_source=\"'{OUT}/E02a/capacity.csv'\" --output-dir {OUT}/E04";;
    e05)         echo "e05_generation.py --set em_source=\"'{OUT}/E02a/capacity.csv'\" --set net_dir=\"'{OUT}/E03/ckpts'\" --output-dir {OUT}/E05";;
    # --- 25 Sep, after the Jerome call: inference cost and scaling (docs/JEROME_CALL_2026-09-25.md Q7/Q11) ---
    # Cost is the whole measurement here, so both arms must get the same hardware. The CPU job
    # asks for a whole node's threads; the GPU job runs the SAME driver with devices=("cpu","gpu")
    # so the cross-device ratio comes from one process on one machine rather than two runs.
    e24-cpu)     echo "e24_inference_cost.py --set devices=\"('cpu',)\" --output-dir {OUT}/E24";;
    e24-gpu)     echo "e24_inference_cost.py --set devices=\"('cpu', 'gpu')\" --output-dir {OUT}/E24gpu";;
    # ================= confirmatory set of 25 Sep, after the Jerome call ==================
    # docs/HPC_CONFIRMATORY_SET.md defines these. Each widens a laptop result across every
    # factor that could plausibly explain it away, so that a conclusion is a property of the
    # model and not of one configuration.
    #
    # E22c: message shapes, everything the laptop run held fixed now swept -- correlation
    # (3), chain length (2), grid resolution (2, which is what separates model error from
    # quadrature WITHOUT appealing to E11), four innovation families, twelve levels, 512
    # chains. 576 cells, resumable.
    e22c)        echo "e22_message_shapes.py --set 'rhos=(0.5, 0.85, 0.95)' --set 'lengths=(32, 128)' --set 'grids=((801, 12.0), (1601, 16.0))' --set n_chains=512 --set 'sites=(1, 2, 4, 8, 16, 31, 63, 127)' --output-dir {OUT}/E22c";;
    # E24c: the cost numbers on a quiet node with a declared thread count. The laptop run was
    # explicitly EXPLORATORY for exactly this reason.
    e24c-cpu)    echo "e24_inference_cost.py --set \"devices=('cpu',)\" --set n_repeat=15 --set scale_repeat=9 --set 'train_sizes=(32, 128, 512, 2048, 8192)' --output-dir {OUT}/E24c";;
    # E24c-gpu: the SAME driver with both devices in one process, so the cross-device ratio
    # comes from one machine and one run rather than from two jobs compared after the fact.
    # Submit with MSD_JOB_ENV="export E24_REQUIRE_GPU=1" so the job FAILS rather than
    # silently producing a CPU-only cost table (see the 25 Sep incident in E24.json).
    e24c-gpu)    echo "e24_inference_cost.py --set \"devices=('cpu', 'gpu')\" --set n_repeat=15 --set scale_repeat=9 --output-dir {OUT}/E24c_gpu";;
    # E25: the MDN-kernel rung of the information ladder -- Jerome's "small neural network
    # that learns a transition kernel". exp_34 has existed unrun since before the call. It is
    # serial with its own CSV resume, so the seeds are split across four jobs and merged.
    e25-s0)      echo "exp_34_information_ladder.py --set seed0=0  --set seeds=4 --output-dir {OUT}/E25_s0";;
    e25-s4)      echo "exp_34_information_ladder.py --set seed0=4  --set seeds=4 --output-dir {OUT}/E25_s4";;
    e25-s8)      echo "exp_34_information_ladder.py --set seed0=8  --set seeds=4 --output-dir {OUT}/E25_s8";;
    e25-s12)     echo "exp_34_information_ladder.py --set seed0=12 --set seeds=4 --output-dir {OUT}/E25_s12";;
    # E23: how many numbers does a BP message need? A MEASUREMENT on the true messages,
    # deliberately prior to building any Fourier solver -- E24 showed an FFT caps at 1.3x
    # and E22 showed |kappa_6| is never small, so the premise had to be tested first.
    e23)         echo "e23_representation.py --output-dir {OUT}/E23";;
    # E24 capacity: the other half of the "small kernel vs huge score network" claim --
    # does the M-step stay flat in dataset size as the MODEL grows?
    e24c-capacity) echo "e24_inference_cost.py --only capacity --set 'cap_sizes=(128, 512, 2048, 8192)' --set train_repeat=7 --output-dir {OUT}/E24c";;
    # E26: generation without a score (Q8). Reads the fitted mixture kernels from the E02a
    # run of the 15 Sep deployment -- an absolute path, because that output lives under a
    # DIFFERENT deployment tag and {OUT} points at this one.
    e26)         echo "e05_generation.py --set em_source=\"'\$HOME/msd-icml/outputs/ea0435a-20260915T104955Z/E02a/capacity.csv'\" --output-dir {OUT}/E26";;
    # E27: Q8's STRONG form -- generation with no score and no reverse SDE. Same E02a
    # kernels as E26 (absolute path, that output lives under a different deployment tag),
    # so every contrast between the two is paired. `sample` and `steps` fan out over cells
    # and want many cpus; `cost` is a TIMING measurement and is a separate job so it does
    # not share a node with a worker pool -- E24's laptop run was downgraded to exploratory
    # for exactly that reason (the machine was not quiet).
    e27)         echo "e27_direct_sampler.py --only sample,steps --set em_source=\"'\$HOME/msd-icml/outputs/ea0435a-20260915T104955Z/E02a/capacity.csv'\" --output-dir {OUT}/E27";;
    e27-cost)    echo "e27_direct_sampler.py --only cost --output-dir {OUT}/E27";;
    # E28: Q9's second half -- does the ranking hold at every noise level? No training: the
    # E03 confirm checkpoints live under the 15 Sep deployment tag, hence the absolute path.
    e28)         echo "e28_per_level_ranking.py --set ckpt_dir=\"'\$HOME/msd-icml/outputs/ea0435a-20260915T104955Z/E03/ckpts'\" --set em_source=\"'\$HOME/msd-icml/outputs/ea0435a-20260915T104955Z/E02a/capacity.csv'\" --set e03_confirm=\"'\$HOME/msd-icml/outputs/ea0435a-20260915T104955Z/E03/confirm.csv'\" --set winners=\"'\$HOME/msd-icml/outputs/ea0435a-20260915T104955Z/E03/winners.json'\" --output-dir {OUT}/E28";;
    # E29: score nets AT the kernel's parameter count -- the arm that can refute the
    # parameter-efficiency claim. Sharded by architecture: six independent ladders.
    e31-window) echo "e29_matched_parameters.py --set 'archs=(\"window\",)' --set 'sizes=(2048,)' --set net_steps=131072 --set 'net_checkpoints=(8000, 16000, 32000, 65536, 131072)' --output-dir {OUT}/E31_window";;
    e31-mlp)    echo "e29_matched_parameters.py --set 'archs=(\"mlp\",)' --set 'sizes=(2048,)' --set net_steps=131072 --set 'net_checkpoints=(8000, 16000, 32000, 65536, 131072)' --output-dir {OUT}/E31_mlp";;
    e31-bigru)  echo "e29_matched_parameters.py --set 'archs=(\"bigru\",)' --set 'sizes=(2048,)' --set net_steps=131072 --set 'net_checkpoints=(8000, 16000, 32000, 65536, 131072)' --output-dir {OUT}/E31_bigru";;
    e31-tf)     echo "e29_matched_parameters.py --set 'archs=(\"transformer\",)' --set 'sizes=(2048,)' --set net_steps=131072 --set 'net_checkpoints=(8000, 16000, 32000, 65536, 131072)' --output-dir {OUT}/E31_tf";;
    e31-tcn)    echo "e29_matched_parameters.py --set 'archs=(\"tcn\",)' --set 'sizes=(2048,)' --set net_steps=131072 --set 'net_checkpoints=(8000, 16000, 32000, 65536, 131072)' --output-dir {OUT}/E31_tcn";;
    e31-unet)   echo "e29_matched_parameters.py --set 'archs=(\"unet\",)' --set 'sizes=(2048,)' --set net_steps=131072 --set 'net_checkpoints=(8000, 16000, 32000, 65536, 131072)' --output-dir {OUT}/E31_unet";;
    # UNCONTENDED reruns (N-29). Every wall-clock case below MUST be submitted with
    # MSD_HPC_EXCLUSIVE=1. The cited E24 and E27 timings were taken on shared nodes -- e27
    # and e27-cost overlapped on cnode02 for three hours of a 4h19m timing job, both mine --
    # and contention inflates the BP-vs-SDE ratio because 400 sequential network evaluations
    # suffer far more than a handful of BLAS calls. It flatters us, so it must be redone.
    e24x-cpu)    echo "e24_inference_cost.py --set \"devices=('cpu',)\" --set n_repeat=15 --set scale_repeat=9 --set 'train_sizes=(32, 128, 512, 2048, 8192)' --output-dir {OUT}/E24x";;
    e24x-gpu)    echo "e24_inference_cost.py --set \"devices=('cpu', 'gpu')\" --set n_repeat=15 --set scale_repeat=9 --output-dir {OUT}/E24x_gpu";;
    e27x-cost)   echo "e27_direct_sampler.py --only cost --output-dir {OUT}/E27x";;
    # E30 at 3x the EM budget, at the two sizes where at_cap actually bound (mdn 3/16 at
    # M=512 and 14/16 at M=2048). M=32 and M=128 are already budget-free (0/16, 2/16) and
    # are reported as such, so rerunning them would triple the work to change nothing.
    # Longer budget helps the LOSING arm, which is the conservative direction for E30's
    # negative result about the neural kernel.
    e30m-s0)  echo "e30_joint_ladder.py --only ladder --set 'seeds=(0, 1, 2, 3,)' --set 'sizes=(512, 2048)' --set 'em_checkpoints=(10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800, 1200, 1800, 2400, 3600)' --set 'mdn_checkpoints=(10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800, 1200, 1800, 2400, 3600)' --output-dir {OUT}/E30m_s0";;
    e30m-s4)  echo "e30_joint_ladder.py --only ladder --set 'seeds=(4, 5, 6, 7,)' --set 'sizes=(512, 2048)' --set 'em_checkpoints=(10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800, 1200, 1800, 2400, 3600)' --set 'mdn_checkpoints=(10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800, 1200, 1800, 2400, 3600)' --output-dir {OUT}/E30m_s4";;
    e30m-s8)  echo "e30_joint_ladder.py --only ladder --set 'seeds=(8, 9, 10, 11,)' --set 'sizes=(512, 2048)' --set 'em_checkpoints=(10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800, 1200, 1800, 2400, 3600)' --set 'mdn_checkpoints=(10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800, 1200, 1800, 2400, 3600)' --output-dir {OUT}/E30m_s8";;
    e30m-s12) echo "e30_joint_ladder.py --only ladder --set 'seeds=(12, 13, 14, 15,)' --set 'sizes=(512, 2048)' --set 'em_checkpoints=(10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800, 1200, 1800, 2400, 3600)' --set 'mdn_checkpoints=(10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800, 1200, 1800, 2400, 3600)' --output-dir {OUT}/E30m_s12";;
    e30-s0)     echo "e30_joint_ladder.py --set 'seeds=(0, 1, 2, 3,)' --output-dir {OUT}/E30_s0";;
    e30-s4)     echo "e30_joint_ladder.py --set 'seeds=(4, 5, 6, 7,)' --output-dir {OUT}/E30_s4";;
    e30-s8)     echo "e30_joint_ladder.py --set 'seeds=(8, 9, 10, 11,)' --output-dir {OUT}/E30_s8";;
    e30-s12)     echo "e30_joint_ladder.py --set 'seeds=(12, 13, 14, 15,)' --output-dir {OUT}/E30_s12";;
    e29-window)  echo "e29_matched_parameters.py --set 'archs=(\"window\",)'      --output-dir {OUT}/E29_window";;
    e29-mlp)     echo "e29_matched_parameters.py --set 'archs=(\"mlp\",)'         --output-dir {OUT}/E29_mlp";;
    e29-bigru)   echo "e29_matched_parameters.py --set 'archs=(\"bigru\",)'       --output-dir {OUT}/E29_bigru";;
    e29-tf)      echo "e29_matched_parameters.py --set 'archs=(\"transformer\",)' --output-dir {OUT}/E29_tf";;
    e29-tcn)     echo "e29_matched_parameters.py --set 'archs=(\"tcn\",)'         --output-dir {OUT}/E29_tcn";;
    e29-unet)    echo "e29_matched_parameters.py --set 'archs=(\"unet\",)'        --output-dir {OUT}/E29_unet";;
    # E25 at MATCHED EM budget: the current run gives em_bp up to 1200 iterations and the MDN
    # 400. The asymmetry favours the baseline, so results are conservative -- but "em_bp had 3x
    # the compute" is a one-line referee objection and removing it costs one rerun.
    e25m-s0)     echo "exp_34_information_ladder.py --set seed0=0  --set seeds=4 --set 'mdn_checkpoints=(10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800, 1200)' --output-dir {OUT}/E25m_s0";;
    e25m-s4)     echo "exp_34_information_ladder.py --set seed0=4  --set seeds=4 --set 'mdn_checkpoints=(10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800, 1200)' --output-dir {OUT}/E25m_s4";;
    e25m-s8)     echo "exp_34_information_ladder.py --set seed0=8  --set seeds=4 --set 'mdn_checkpoints=(10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800, 1200)' --output-dir {OUT}/E25m_s8";;
    e25m-s12)    echo "exp_34_information_ladder.py --set seed0=12 --set seeds=4 --set 'mdn_checkpoints=(10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800, 1200)' --output-dir {OUT}/E25m_s12";;
    # E27 cost at LARGE batch, where E24 puts BP's crossover with the transformer (~12,600):
    # states the one-sweep speed-up where BP is launch-bound and cheapest, not just at B=128.
    e27-cost-big) echo "e27_direct_sampler.py --only cost --set 'cost_batch=(2048, 8192, 32768)' --set 'steps_ladder=(100, 400)' --output-dir {OUT}/E27big";;
    # ================= 1 Oct: the phi^4 field, the second laboratory (Jerome and Marc) ==================
    # E32 is deterministic and also runs on the laptop; the cluster copy is the registered one for
    # the refinement part at (1601, 8) on the L = 128 cells. E33 is sharded by seed into its own
    # directories (N-27): four kernel jobs on the CPU partition, the network screen and two
    # network jobs on the A100 partition (MSD_HPC_GRES, MSD_HPC_VENV=venv-cuda), chained --after
    # the screen. The oracles job is minutes.
    e32)         echo "e32_field_oracles.py --output-dir {OUT}/E32";;
    e33-oracles) echo "e33_field_learning.py --only oracles --output-dir {OUT}/E33o";;
    e33-k-s0)    echo "e33_field_learning.py --only kernels --set 'seeds=(0, 1, 2, 3)' --output-dir {OUT}/E33k_s0";;
    e33-k-s4)    echo "e33_field_learning.py --only kernels --set 'seeds=(4, 5, 6, 7)' --output-dir {OUT}/E33k_s4";;
    e33-k-s8)    echo "e33_field_learning.py --only kernels --set 'seeds=(8, 9, 10, 11)' --output-dir {OUT}/E33k_s8";;
    e33-k-s12)   echo "e33_field_learning.py --only kernels --set 'seeds=(12, 13, 14, 15)' --output-dir {OUT}/E33k_s12";;
    e33-screen)  echo "e33_field_learning.py --only screen --output-dir {OUT}/E33n";;
    # E33 amendment 1 (1 Oct, afternoon): the physicist's parametrisation of the learned pair energy, its
    # own shards so the four registered arms' CSVs are never touched (N-27). Same cells, seeds, sizes.
    e33-q-s0)    echo "e33_field_learning.py --only kernels --set 'arms=(\"em_pair_quartic\",)' --set 'seeds=(0, 1, 2, 3)' --output-dir {OUT}/E33q_s0";;
    e33-q-s4)    echo "e33_field_learning.py --only kernels --set 'arms=(\"em_pair_quartic\",)' --set 'seeds=(4, 5, 6, 7)' --output-dir {OUT}/E33q_s4";;
    e33-q-s8)    echo "e33_field_learning.py --only kernels --set 'arms=(\"em_pair_quartic\",)' --set 'seeds=(8, 9, 10, 11)' --output-dir {OUT}/E33q_s8";;
    e33-q-s12)   echo "e33_field_learning.py --only kernels --set 'arms=(\"em_pair_quartic\",)' --set 'seeds=(12, 13, 14, 15)' --output-dir {OUT}/E33q_s12";;
    e33-nets-s0) echo "e33_field_learning.py --only nets --set 'seeds=(0, 1, 2, 3, 4, 5, 6, 7)' --set winners=\"'auto:{OUT}/E33n/screening.csv'\" --output-dir {OUT}/E33n_s0";;
    e33-nets-s8) echo "e33_field_learning.py --only nets --set 'seeds=(8, 9, 10, 11, 12, 13, 14, 15)' --set winners=\"'auto:{OUT}/E33n/screening.csv'\" --output-dir {OUT}/E33n_s8";;
    # E34: the physics of the field and the clean-data interface (Jerome's note, sections 16.1 and
    # 24.5). `clean` has no E-step and is one job; `physics_learned` waits for E33's kernels.
    e34-clean)   echo "e34_field_physics.py --only clean --output-dir {OUT}/E34c";;
    # --- 5 Oct: E35x and E36x, the two laptop designs at the protocol's sixteen seeds (registry E35x.json,
    # E36x.json); E36x runs only the clean part, with the MDN's ladder extended to 2000 (its E36 clause was at cap).
    e35x-s0)     echo "e35_state_augmentation.py --set 'seeds=(0, 1, 2, 3, 4, 5, 6, 7)' --output-dir {OUT}/E35x_s0";;
    e35x-s8)     echo "e35_state_augmentation.py --set 'seeds=(8, 9, 10, 11, 12, 13, 14, 15)' --output-dir {OUT}/E35x_s8";;
    e36x-s0)     echo "e36_stride_protocol.py --only clean --set 'seeds=(0, 1, 2, 3, 4, 5, 6, 7)' --set 'clean_checkpoints=(1, 2, 4, 8, 16, 32, 64, 120, 220, 400, 700, 1200, 2000)' --output-dir {OUT}/E36x_s0";;
    e36x-s8)     echo "e36_stride_protocol.py --only clean --set 'seeds=(8, 9, 10, 11, 12, 13, 14, 15)' --set 'clean_checkpoints=(1, 2, 4, 8, 16, 32, 64, 120, 220, 400, 700, 1200, 2000)' --output-dir {OUT}/E36x_s8";;
    # --- 6 Oct: E38, peak memory per call (the note's section 9.8); one measurement at a time, Linux for /proc/self/statm
    e38-memory)  echo "e38_memory.py --output-dir {OUT}/E38";;
    # --- 8 Oct: E41 (the MDN kernel at four times E33's EM budget) and E42 (the site energy's barrier read-out at larger M);
    # both are the frozen e33 driver at other settings (registry E41.json, E42.json). Shards are disjoint seeds, one directory each.
    e41-s0)     echo "e33_field_learning.py --only kernels --set 'arms=(\"em_mdn\",)' --set 'cells=(\"T0.3_h1_L32\", \"T0.5_iso_L32\", \"T1_iso_L32\", \"T2_iso_L32\")' --set 'sizes=(2048,)' --set 'seeds=(0, 1)' --set 'em_checkpoints=(10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800, 1200, 1800, 2400, 3600, 4800)' --output-dir {OUT}/E41_s0";;
    e41-s2)     echo "e33_field_learning.py --only kernels --set 'arms=(\"em_mdn\",)' --set 'cells=(\"T0.3_h1_L32\", \"T0.5_iso_L32\", \"T1_iso_L32\", \"T2_iso_L32\")' --set 'sizes=(2048,)' --set 'seeds=(2, 3)' --set 'em_checkpoints=(10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800, 1200, 1800, 2400, 3600, 4800)' --output-dir {OUT}/E41_s2";;
    e41-s4)     echo "e33_field_learning.py --only kernels --set 'arms=(\"em_mdn\",)' --set 'cells=(\"T0.3_h1_L32\", \"T0.5_iso_L32\", \"T1_iso_L32\", \"T2_iso_L32\")' --set 'sizes=(2048,)' --set 'seeds=(4, 5)' --set 'em_checkpoints=(10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800, 1200, 1800, 2400, 3600, 4800)' --output-dir {OUT}/E41_s4";;
    e41-s6)     echo "e33_field_learning.py --only kernels --set 'arms=(\"em_mdn\",)' --set 'cells=(\"T0.3_h1_L32\", \"T0.5_iso_L32\", \"T1_iso_L32\", \"T2_iso_L32\")' --set 'sizes=(2048,)' --set 'seeds=(6, 7)' --set 'em_checkpoints=(10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800, 1200, 1800, 2400, 3600, 4800)' --output-dir {OUT}/E41_s6";;
    e42-s0)     echo "e33_field_learning.py --only kernels --set 'arms=(\"em_pair_quartic\",)' --set 'cells=(\"T1_iso_L32\", \"T2_iso_L32\")' --set 'sizes=(8192, 32768)' --set 'seeds=(0, 1, 2, 3)' --output-dir {OUT}/E42_s0";;
    e42-s4)     echo "e33_field_learning.py --only kernels --set 'arms=(\"em_pair_quartic\",)' --set 'cells=(\"T1_iso_L32\", \"T2_iso_L32\")' --set 'sizes=(8192, 32768)' --set 'seeds=(4, 5, 6, 7)' --output-dir {OUT}/E42_s4";;
    e42-s8)     echo "e33_field_learning.py --only kernels --set 'arms=(\"em_pair_quartic\",)' --set 'cells=(\"T1_iso_L32\", \"T2_iso_L32\")' --set 'sizes=(8192, 32768)' --set 'seeds=(8, 9, 10, 11)' --output-dir {OUT}/E42_s8";;
    e42-s12)     echo "e33_field_learning.py --only kernels --set 'arms=(\"em_pair_quartic\",)' --set 'cells=(\"T1_iso_L32\", \"T2_iso_L32\")' --set 'sizes=(8192, 32768)' --set 'seeds=(12, 13, 14, 15)' --output-dir {OUT}/E42_s12";;
    # --- 8 Oct: E46, is the b = 0 gain of the augmented kernel the reflection symmetry (registry E46.json); two shards of eight seeds
    e46-s0)      echo "e46_symmetry_diagnostic.py --set 'seeds=(0, 1, 2, 3, 4, 5, 6, 7)' --output-dir {OUT}/E46_s0";;
    e46-s8)      echo "e46_symmetry_diagnostic.py --set 'seeds=(8, 9, 10, 11, 12, 13, 14, 15)' --output-dir {OUT}/E46_s8";;
    # --- 8 Oct: E43, the price and the benefit of an unrestricted kernel (registry E43.json): lab A on E33's cells, lab B on a Laplace-bond chain
    e43a-s0)     echo "e43_free_kernel.py --only kernels --set 'seeds=(0, 1, 2, 3)' --output-dir {OUT}/E43a_s0";;
    e43a-s4)     echo "e43_free_kernel.py --only kernels --set 'seeds=(4, 5, 6, 7)' --output-dir {OUT}/E43a_s4";;
    e43a-s8)     echo "e43_free_kernel.py --only kernels --set 'seeds=(8, 9, 10, 11)' --output-dir {OUT}/E43a_s8";;
    e43a-s12)     echo "e43_free_kernel.py --only kernels --set 'seeds=(12, 13, 14, 15)' --output-dir {OUT}/E43a_s12";;
    e43b-s0)     echo "e43_free_kernel.py --only kernels --set 'cells=(\"LAP_B_L32\",)' --set 'arms=(\"em_loglinear\", \"em_pair_quartic\", \"em_tilted_spline\", \"em_mixture\")' --set 'seeds=(0, 1, 2, 3)' --output-dir {OUT}/E43b_s0";;
    e43b-s4)     echo "e43_free_kernel.py --only kernels --set 'cells=(\"LAP_B_L32\",)' --set 'arms=(\"em_loglinear\", \"em_pair_quartic\", \"em_tilted_spline\", \"em_mixture\")' --set 'seeds=(4, 5, 6, 7)' --output-dir {OUT}/E43b_s4";;
    # --- 8 Oct: E44, non-equilibrium snapshots (registry E44.json); two shards of four seeds
    e44-s0)      echo "e44_quench.py --set 'seeds=(0, 1, 2, 3)' --output-dir {OUT}/E44_s0";;
    e44-s4)      echo "e44_quench.py --set 'seeds=(4, 5, 6, 7)' --output-dir {OUT}/E44_s4";;
    # --- 9 Oct: E47 (the coarse grid: learned estimator and exclusive-node timing), E48 (the MDN with ten times the clean ladder), E49 (the MDN on the out-of-class chain)
    e47b-s0)     echo "e47_coarse_grid.py --only learned --set 'seeds=(0, 1, 2, 3)' --output-dir {OUT}/E47b_s0";;
    e47b-s4)     echo "e47_coarse_grid.py --only learned --set 'seeds=(4, 5, 6, 7)' --output-dir {OUT}/E47b_s4";;
    # timing: submit with MSD_HPC_EXCLUSIVE=1 (N-29); E24's own scaling part, at the grid sizes E24x never covered
    e47-time)    echo "e24_inference_cost.py --only scaling --set \"devices=('cpu',)\" --set 'scale_grids=(41, 51, 61, 81, 101, 151, 201, 401)' --set 'scale_batches=(512,)' --set 'scale_sites=(32,)' --set scale_repeat=9 --output-dir {OUT}/E47t";;
    e48-s0)      echo "e36_stride_protocol.py --only clean --set 'arms=(\"em_mdn\",)' --set 'seeds=(0, 1, 2, 3)' --set 'clean_checkpoints=(1, 2, 4, 8, 16, 32, 64, 120, 220, 400, 700, 1200, 2000, 3200, 5000, 8000, 12000, 16000)' --output-dir {OUT}/E48_s0";;
    e48-s4)      echo "e36_stride_protocol.py --only clean --set 'arms=(\"em_mdn\",)' --set 'seeds=(4, 5, 6, 7)' --set 'clean_checkpoints=(1, 2, 4, 8, 16, 32, 64, 120, 220, 400, 700, 1200, 2000, 3200, 5000, 8000, 12000, 16000)' --output-dir {OUT}/E48_s4";;
    e48-s8)      echo "e36_stride_protocol.py --only clean --set 'arms=(\"em_mdn\",)' --set 'seeds=(8, 9, 10, 11)' --set 'clean_checkpoints=(1, 2, 4, 8, 16, 32, 64, 120, 220, 400, 700, 1200, 2000, 3200, 5000, 8000, 12000, 16000)' --output-dir {OUT}/E48_s8";;
    e48-s12)      echo "e36_stride_protocol.py --only clean --set 'arms=(\"em_mdn\",)' --set 'seeds=(12, 13, 14, 15)' --set 'clean_checkpoints=(1, 2, 4, 8, 16, 32, 64, 120, 220, 400, 700, 1200, 2000, 3200, 5000, 8000, 12000, 16000)' --output-dir {OUT}/E48_s12";;
    e49-s0)      echo "e43_free_kernel.py --only kernels --set 'cells=(\"LAP_B_L32\",)' --set 'arms=(\"em_mdn\",)' --set 'seeds=(0, 1, 2, 3)' --output-dir {OUT}/E49_s0";;
    e49-s4)      echo "e43_free_kernel.py --only kernels --set 'cells=(\"LAP_B_L32\",)' --set 'arms=(\"em_mdn\",)' --set 'seeds=(4, 5, 6, 7)' --output-dir {OUT}/E49_s4";;
    e34-physics) echo "e34_field_physics.py --only physics_truth --output-dir {OUT}/E34p";;
    # E55 (26 Oct 2026): GPU parts with MSD_HPC_GRES=gpu:1 MSD_HPC_VENV=venv-cuda MSD_JOB_ENV="export BP_DEVICE=gpu";
    # one shard per cell (e55-<part>-<cell id>), each its own output directory (N-27: no shared merged CSV).
    e55-timing)  echo "e55_unet_energy.py --only timing --output-dir {OUT}/E55_timing";;
    e55-timing8) echo "e55_unet_energy.py --only timing --set \"timing_probes=[('unet', {'base': 64, 'lr': 0.0002, 'rep': 0}, 'T0.3_h1_L32', 2048), ('unet', {'base': 64, 'lr': 0.0002, 'rep': 1}, 'T0.3_h1_L32', 2048), ('unet', {'base': 64, 'lr': 0.0002, 'rep': 2}, 'T0.3_h1_L32', 2048), ('unet', {'base': 64, 'lr': 0.0002, 'rep': 3}, 'T0.3_h1_L32', 2048), ('unet', {'base': 64, 'lr': 0.0002, 'rep': 4}, 'T0.3_h1_L32', 2048), ('unet', {'base': 64, 'lr': 0.0002, 'rep': 5}, 'T0.3_h1_L32', 2048), ('unet', {'base': 64, 'lr': 0.0002, 'rep': 6}, 'T0.3_h1_L32', 2048), ('unet', {'base': 64, 'lr': 0.0002, 'rep': 7}, 'T0.3_h1_L32', 2048)]\" --output-dir {OUT}/E55_timing8";;
    e55-timingc) echo "e55_unet_energy.py --only timing --set timing_steps=6000 --set \"timing_probes=[('unet', {'base': 128, 'lr': 0.0002, 'compile': False}, 'T0.3_h1_L32', 2048), ('unet', {'base': 128, 'lr': 0.0002, 'compile': True, 'compile_mode': 'default'}, 'T0.3_h1_L32', 2048), ('unet', {'base': 128, 'lr': 0.0002, 'compile': True}, 'T0.3_h1_L32', 2048), ('unet', {'base': 128, 'lr': 0.0002, 'compile': False}, 'T0.3_h1_L512', 2048), ('unet', {'base': 128, 'lr': 0.0002, 'compile': True}, 'T0.3_h1_L512', 2048), ('window', {'lr': 0.0002, 'compile': True}, 'T0.3_h1_L512', 2048)]\" --output-dir {OUT}/E55_timingc";;
    e55-timing8c) echo "e55_unet_energy.py --only timing --set timing_steps=6000 --set \"timing_probes=[('unet', {'base': 64, 'lr': 0.0002, 'rep': 0, 'compile': True}, 'T0.3_h1_L32', 2048), ('unet', {'base': 64, 'lr': 0.0002, 'rep': 1, 'compile': True}, 'T0.3_h1_L32', 2048), ('unet', {'base': 64, 'lr': 0.0002, 'rep': 2, 'compile': True}, 'T0.3_h1_L32', 2048), ('unet', {'base': 64, 'lr': 0.0002, 'rep': 3, 'compile': True}, 'T0.3_h1_L32', 2048), ('unet', {'base': 64, 'lr': 0.0002, 'rep': 4, 'compile': True}, 'T0.3_h1_L32', 2048), ('unet', {'base': 64, 'lr': 0.0002, 'rep': 5, 'compile': True}, 'T0.3_h1_L32', 2048), ('unet', {'base': 64, 'lr': 0.0002, 'rep': 6, 'compile': True}, 'T0.3_h1_L32', 2048), ('unet', {'base': 64, 'lr': 0.0002, 'rep': 7, 'compile': True}, 'T0.3_h1_L32', 2048)]\" --output-dir {OUT}/E55_timing8c";;
    e55-timing3) echo "e55_unet_energy.py --only timing --set timing_steps=3000 --set \"timing_probes=[('unet', {'base': 32, 'lr': 0.0002, 'rep': 0}, 'T0.3_h1_L32', 2048), ('unet', {'base': 32, 'lr': 0.0002, 'rep': 1}, 'T0.3_h1_L32', 2048), ('unet', {'base': 32, 'lr': 0.0002, 'rep': 2}, 'T0.3_h1_L32', 2048), ('window', {'lr': 0.0002}, 'T0.3_h1_L32', 2048), ('unet', {'base': 32, 'lr': 0.0002, 'rep': 3}, 'T0.3_h1_L32', 2048)]\" --output-dir {OUT}/E55_timing3";;
    e55-cost)    echo "e55_unet_energy.py --only cost --output-dir {OUT}/E55_cost";;
    e55-oracles) echo "e55_unet_energy.py --only oracles --output-dir {OUT}/E55_oracles";;
    e55-winners) echo "e55_unet_energy.py --only winners --set screen_glob=\"'{OUT}/E55_screen_*/screening.csv'\" --output-dir {OUT}/E55_winners";;
    # 29 Oct: the winners of the seven finished screens, in their own directory, so that the main jobs of those cells need
    # not wait for the 512-site screen; MSD_E55_WINNERS=E55_winners7 points nets/kern/gen jobs at it (same rule, per cell)
    e55-winners7) echo "e55_unet_energy.py --only winners --set screen_glob=\"'{OUT}/E55_screen_*/screening.csv'\" --output-dir {OUT}/E55_winners7";;
    e55-gen-*)
      local cell=${1#e55-gen-}
      echo "e55_unet_energy.py --only gen --set \"cells=('$cell',)\" --set winners=\"'{OUT}/${MSD_E55_WINNERS:-E55_winners}/winners.json'\" --set \"gen_kernel_csvs=('{OUT}/E55_kern_$cell/kernels.csv', '{OUT}/E55_kern_$cell/pair.csv')\" --output-dir {OUT}/E55_gen_$cell";;
    e55-screen-*|e55-nets-*|e55-energy-*|e55-pair-*|e55-kern-*)
      local rest=${1#e55-}; local part=${rest%%-*}; local cell=${rest#*-}; local extra="" only=$part
      [[ $part != screen ]] && extra="--set winners=\"'{OUT}/${MSD_E55_WINNERS:-E55_winners}/winners.json'\""
      [[ $part == kern ]] && only="energy,pair"     # one job per cell for both kernel parts (QoS: 30 submitted jobs)
      echo "e55_unet_energy.py --only $only --set \"cells=('$cell',)\" $extra --output-dir {OUT}/E55_${part}_$cell";;
    # E56 (29 Oct 2026, registry E56.json): kernel families on the Laplace chain, CPU. The dev parts (timing, then the
    # energy-width screen) write E56_dev; the fits are four shards of four seeds (N-27), each reading the screen's
    # winners.json, so they can be chained with --after <screen id>; the densities of each shard come with it.
    e56-timing)  echo "e56_kernel_families.py --only timing --output-dir {OUT}/E56_dev";;
    e56-screen)  echo "e56_kernel_families.py --only screen --output-dir {OUT}/E56_dev";;
    e56-s0|e56-s4|e56-s8|e56-s12)
      local s=${1#e56-s}
      echo "e56_kernel_families.py --only fit,densities --set 'seeds=($s, $((s + 1)), $((s + 2)), $((s + 3)))' --set winners=\"'{OUT}/E56_dev/winners.json'\" --output-dir {OUT}/E56_s$s";;
    # E57 (30 Oct 2026, registry E57.json): one job per (part, chain), each its own directory (N-27). The timing part
    # times the energy kernel at its widest screened width (64); the kernel jobs read E56's screen winner from E56's
    # deployment (MSD_E56_TAG, default the 30 Oct deployment), so they must be submitted after E56's screen finished.
    e57-timing)  echo "e57_chain_families.py --only timing --set energy_hidden=64 --output-dir {OUT}/E57_dev";;
    # E58 (31 Oct 2026, registry E58.json): clean-data kernels per (chain, seed half) and per field cell, and one job for
    # both networks on every cell (N-27: each its own directory).
    e58-kern-lap-s0) echo "e58_clean_kernel.py --only kernels --set \"cells=('laplace',)\" --set 'laplace_seeds=(0, 1, 2, 3, 4, 5, 6, 7)' --output-dir {OUT}/E58_kern_lap_s0";;
    e58-kern-lap-s8) echo "e58_clean_kernel.py --only kernels --set \"cells=('laplace',)\" --set 'laplace_seeds=(8, 9, 10, 11, 12, 13, 14, 15)' --output-dir {OUT}/E58_kern_lap_s8";;
    e58-kern-T0.3_h1_L32|e58-kern-T1_iso_L32)
      local cell=${1#e58-kern-}
      echo "e58_clean_kernel.py --only kernels --set \"cells=('$cell',)\" --output-dir {OUT}/E58_kern_$cell";;
    e58-nets)    echo "e58_clean_kernel.py --only nets --output-dir {OUT}/E58_nets";;
    e59)         echo "e59_forecasting.py --only forecast --output-dir {OUT}/E59";;
    # E60 (2 Nov 2026, registry E60.json): the free 2-D mixture on E33's slide-15 cells, two cells per job (N-27).
    e60-a)       echo "e60_free_mixture.py --only kernels --set \"cells=('T0.3_h1_L32', 'T0.5_iso_L32')\" --output-dir {OUT}/E60_a";;
    e60-b)       echo "e60_free_mixture.py --only kernels --set \"cells=('T1_iso_L32', 'T2_iso_L32')\" --output-dir {OUT}/E60_b";;
    # E61 (2 Nov 2026, registry E61.json): kernels in four jobs of up to two chains, the networks in one (N-27).
    e61-k-gl)    echo "e61_chain_panel.py --only kernels --set \"chains=('gauss', 'laplace')\" --output-dir {OUT}/E61_k_gl";;
    e61-k-su)    echo "e61_chain_panel.py --only kernels --set \"chains=('student', 'uniform')\" --output-dir {OUT}/E61_k_su";;
    e61-k-sp)    echo "e61_chain_panel.py --only kernels --set \"chains=('skew', 'pearson')\" --output-dir {OUT}/E61_k_sp";;
    e61-k-lv)    echo "e61_chain_panel.py --only kernels --set \"chains=('langevin',)\" --output-dir {OUT}/E61_k_lv";;
    e61-nets)    echo "e61_chain_panel.py --only nets --output-dir {OUT}/E61_nets";;
    # E62 (2 Nov 2026, registry E62.json): the AR(2) arms in four jobs by phi2 (bundles first, cached in the job's own
    # directory), wind in one (N-27).
    e62-p1)      echo "e62_second_order.py --only bundles,arms --set 'phi2=(-0.3, 0.0)' --output-dir {OUT}/E62_p1";;
    e62-p2)      echo "e62_second_order.py --only bundles,arms --set 'phi2=(0.1, 0.2)' --output-dir {OUT}/E62_p2";;
    e62-p3)      echo "e62_second_order.py --only bundles,arms --set 'phi2=(0.3, 0.4)' --output-dir {OUT}/E62_p3";;
    e62-p4)      echo "e62_second_order.py --only bundles,arms --set 'phi2=(0.6,)' --output-dir {OUT}/E62_p4";;
    e62-wind)    echo "e62_second_order.py --only wind --output-dir {OUT}/E62_wind";;
    # E63 (3 Nov 2026, registry E63.json): timings. Submit with MSD_HPC_EXCLUSIVE=1 MSD_HPC_THREADS=1 (a wall-clock
    # experiment, N-29); the GPU job with MSD_HPC_GRES=gpu:1 MSD_HPC_VENV=venv-cuda.
    e63-timing)     echo "e63_compute.py --only timing --output-dir {OUT}/E63";;
    e63-timing-gpu) echo "e63_compute.py --only timing_gpu --output-dir {OUT}/E63_gpu";;
    # E64 (3 Nov 2026, registry E64.json): generation, every arm of a (seed, N) in one cell, one job.
    e64)         echo "e64_generation.py --only gen --output-dir {OUT}/E64";;
    e69)         echo "e69_small_t.py --only gate,cells --output-dir {OUT}/E69";;
    # E70 (9 Nov 2026, registry E70.json): the neural kernel arms refitted with the optimiser restart (energy_fresh).
    e70-lap-em-s0|e70-lap-em-s8)
      local s=${1#e70-lap-em-s}
      echo "e56_kernel_families.py --only fit --set \"arms=('energy',)\" --set energy_hidden=16 --set energy_fresh=True --set 'seeds=($s, $((s+1)), $((s+2)), $((s+3)), $((s+4)), $((s+5)), $((s+6)), $((s+7)))' --output-dir {OUT}/E70_lap_em_s$s";;
    e70-clean-lap-s0|e70-clean-lap-s8)
      local s=${1#e70-clean-lap-s}
      echo "e58_clean_kernel.py --only kernels --set \"cells=('laplace',)\" --set \"kernel_arms=('energy_h16',)\" --set energy_fresh=True --set 'laplace_seeds=($s, $((s+1)), $((s+2)), $((s+3)), $((s+4)), $((s+5)), $((s+6)), $((s+7)))' --output-dir {OUT}/E70_clean_lap_s$s";;
    e70-clean-T0.3_h1_L32|e70-clean-T1_iso_L32)
      local cell=${1#e70-clean-}
      echo "e58_clean_kernel.py --only kernels --set \"cells=('$cell',)\" --set \"kernel_arms=('energy_h16',)\" --set energy_fresh=True --output-dir {OUT}/E70_clean_$cell";;
    e70-field-em)
      echo "e55_unet_energy.py --only energy --set \"cells=('T0.3_h1_L32',)\" --set energy_fresh=True --set winners=\"'{OUT}/../${MSD_E55_TAG:-ecfd68c-20261027T213459Z}/E55_winners/winners.json'\" --output-dir {OUT}/E70_field_em";;
    e71-n512)    echo "e71_views.py --only fit --set 'sizes=(512,)' --output-dir {OUT}/E71_n512";;
    e71-n128)    echo "e71_views.py --only fit --set 'sizes=(32, 128)' --output-dir {OUT}/E71_n128";;
    e72)         echo "e72_small_t_field.py --only gate,cells --output-dir {OUT}/E72";;
    e73-regime)  echo "e73_real_and_hidden.py --only regime --output-dir {OUT}/E73_regime";;
    e73-real)    echo "e73_real_and_hidden.py --only describe,real --output-dir {OUT}/E73_real";;
    e74)         echo "e74_generation_hard.py --only gen --output-dir {OUT}/E74";;
    # E75 (10 Nov 2026, registry E75.json): the grid ablation's citable timing. Submit with MSD_HPC_EXCLUSIVE=1
    # MSD_HPC_THREADS=1 (single-thread BP time per sequence; the other parts run on the laptop).
    e75-timing)  echo "e75_grid_ablation.py --only timing --output-dir {OUT}/E75_timing";;
    # the laptop run was abandoned on 12 Nov (the user's laptop is unavailable): bundles, oracle and learned run here, 4 h.
    e75-main)    echo "e75_grid_ablation.py --only bundles,oracle,learned --output-dir {OUT}/E75";;
    # E65 (3 Nov 2026, registry E65.json): kernel refits by seed half (the 30-job cap), the networks in one job (N-27).
    e65-k-h0|e65-k-h8)
      local s0=${1#e65-k-h}
      local seeds; seeds=$(for ((i = s0; i < s0 + 8; i++)); do printf "%d, " $i; done)
      echo "e65_selection.py --only kernels --set 'seeds=($seeds)' --output-dir {OUT}/E65_k_h$s0";;
    e65-nets)    echo "e65_selection.py --only nets --output-dir {OUT}/E65_nets";;
    # E66 (3 Nov 2026, registry E66.json): the learning-rate screen, then two fit jobs by seed half that read its
    # winners.json (submit them --after the screen) (N-27).
    e66-screen)  echo "e66_bp_dsm.py --only screen --output-dir {OUT}/E66_dev";;
    e66-fit-h0|e66-fit-h8)
      local s0=${1#e66-fit-h}
      local seeds; seeds=$(for ((i = s0; i < s0 + 8; i++)); do printf "%d, " $i; done)
      echo "e66_bp_dsm.py --only fit --set 'seeds=($seeds)' --set \"winners='{OUT}/E66_dev/winners.json'\" --output-dir {OUT}/E66_h$s0";;
    # E67 (3 Nov 2026, registry E67.json): the grid check, the timing (MSD_HPC_EXCLUSIVE=1 MSD_HPC_THREADS=16), kernel
    # fits by seed half on `compute` (a neural M-step is ~35 s at any N: fits run 6-18 h), the networks in one job (N-27).
    e67-check)   echo "e67_vector_state.py --only gridcheck --output-dir {OUT}/E67_check";;
    e67-timing)  echo "e67_vector_state.py --only timing --output-dir {OUT}/E67_timing";;
    e67-k-h0|e67-k-h4)
      local s0=${1#e67-k-h}
      local seeds; seeds=$(for ((i = s0; i < s0 + 4; i++)); do printf "%d, " $i; done)
      echo "e67_vector_state.py --only kernels --set 'seeds=($seeds)' --output-dir {OUT}/E67_k_h$s0";;
    e67-nets)    echo "e67_vector_state.py --only nets --output-dir {OUT}/E67_nets";;
    # E80-E82 (13 Nov 2026, registries E80.json-E82.json): the review experiments. One directory per job (N-27).
    # E80: the networks at their best on the Laplace chain, one job per training size (16 CPUs each).
    e80-n2048)   echo "e80_nets_at_best.py --only nets --set 'sizes=(2048,)' --output-dir {OUT}/E80_n2048";;
    e80-n8192)   echo "e80_nets_at_best.py --only nets --set 'sizes=(8192,)' --output-dir {OUT}/E80_n8192";;
    e80-n32768)  echo "e80_nets_at_best.py --only nets --set 'sizes=(32768,)' --output-dir {OUT}/E80_n32768";;
    e80-n131072) echo "e80_nets_at_best.py --only kernels,nets --set 'sizes=(131072,)' --output-dir {OUT}/E80_n131072";;
    # E81: BP plus a learned correction, on E62's second-order chains and on E73's hidden-regime chain.
    e81-ar2)     echo "e81_bp_residual.py --only bundles,arms --output-dir {OUT}/E81_ar2";;
    e81-regime)  echo "e81_bp_residual.py --only regime --output-dir {OUT}/E81_regime";;
    # E82: the binary tree with hidden internal nodes; the gates in their own directory, the arms by seed half.
    e82-check)   echo "e82_tree.py --only check --output-dir {OUT}/E82_check";;
    e82-s0)      echo "e82_tree.py --only bundles,arms --set 'seeds=(0, 1, 2, 3)' --output-dir {OUT}/E82_s0";;
    e82-s4)      echo "e82_tree.py --only bundles,arms --set 'seeds=(4, 5, 6, 7)' --output-dir {OUT}/E82_s4";;
    # E83-E87 (19 Nov 2026, Jerome's review experiments; registry E83-E87.json). defq at 16 CPUs except e86-n32768,
    # which needs the compute partition (3-day limit): MSD_HPC_PARTITION=compute MSD_HPC_TIME=3-00:00:00.
    e83-h1)      echo "e83_fgn.py --only arms --set 'hurst=(0.3, 0.5)' --output-dir {OUT}/E83_h1";;
    e83-h2)      echo "e83_fgn.py --only arms --set 'hurst=(0.6, 0.7)' --output-dir {OUT}/E83_h2";;
    e83-h3)      echo "e83_fgn.py --only arms --set 'hurst=(0.8, 0.9)' --output-dir {OUT}/E83_h3";;
    e84-check)   echo "e84_calcium.py --only check --output-dir {OUT}/E84_check";;
    e84-kern-a)  echo "e84_calcium.py --only kernels --set \"chains=('calcium_a',)\" --output-dir {OUT}/E84_kern_a";;
    e84-kern-b)  echo "e84_calcium.py --only kernels --set \"chains=('calcium_b',)\" --output-dir {OUT}/E84_kern_b";;
    # 19 Nov afternoon: the kernel jobs above finish only 27 and 16 of their 40 n = 2048 cells in 13 h, so the n = 512 and
    # 128 cells run in parallel in their own folders, and the n = 2048 leftovers resume in the same folder after the
    # first job ends (MSD_HPC_DEP=afterany: a TIMEOUT never satisfies afterok). Same cells, same seeds, same code.
    e84-kern-a-small)  echo "e84_calcium.py --only kernels --set \"chains=('calcium_a',)\" --set 'sizes=(512, 128)' --output-dir {OUT}/E84_kern_a_small";;
    e84-kern-b-small)  echo "e84_calcium.py --only kernels --set \"chains=('calcium_b',)\" --set 'sizes=(512, 128)' --output-dir {OUT}/E84_kern_b_small";;
    e84-kern-a-resume) echo "e84_calcium.py --only kernels --set \"chains=('calcium_a',)\" --set 'sizes=(2048,)' --output-dir {OUT}/E84_kern_a";;
    e84-kern-b-resume) echo "e84_calcium.py --only kernels --set \"chains=('calcium_b',)\" --set 'sizes=(2048,)' --output-dir {OUT}/E84_kern_b";;
    e84-nets)    echo "e84_calcium.py --only nets --output-dir {OUT}/E84_nets";;
    e85)         echo "e85_field_nets.py --only nets --output-dir {OUT}/E85";;
    e86-n8192)   echo "e86_em_large_n.py --only mixture,energy --set 'sizes=(8192,)' --output-dir {OUT}/E86_n8192";;
    e86-n32768)  echo "e86_em_large_n.py --only mixture,energy --set 'sizes=(32768,)' --output-dir {OUT}/E86_n32768";;
    e87-s0)      echo "e87_net_losses.py --only floors,nets --set 'seeds=(0, 1, 2, 3)' --output-dir {OUT}/E87_s0";;
    e87-s4)      echo "e87_net_losses.py --only floors,nets --set 'seeds=(4, 5, 6, 7)' --output-dir {OUT}/E87_s4";;
    # E88-E91 (20 Nov 2026; registry E88-E91.json). E88 reads the Spikefinder training set from
    # ~/msd-icml/data/spikefinder/train/spikefinder.train (copied there by hand, not in git). E90 and E91 need the compute
    # partition: MSD_HPC_PARTITION=compute MSD_HPC_TIME=3-00:00:00.
    e88-check)   echo "e88_spikefinder.py --only check --output-dir {OUT}/E88_check2";;
    e88-base)    echo "e88_spikefinder.py --only baselines --output-dir {OUT}/E88_base2";;
    e88-kern-a)  echo "e88_spikefinder.py --only kernels --set 'datasets=(1, 2, 3, 4, 5)' --output-dir {OUT}/E88_kern_a2";;
    e88-kern-b)  echo "e88_spikefinder.py --only kernels --set 'datasets=(6, 7, 8, 9, 10)' --output-dir {OUT}/E88_kern_b2";;
    e88-nets)    echo "e88_spikefinder.py --only nets --output-dir {OUT}/E88_nets2";;
    # E96 (25 Nov 2026; registry E96.json): real calcium with the paper's model set at n = 16-512, E88's data and splits.
    e96-ref)     echo "e96_spikefinder_arms.py --only ref --output-dir {OUT}/E96_ref";;
    e96-kern-a)  echo "e96_spikefinder_arms.py --only kernels --set 'datasets=(1, 2, 3, 4, 5)' --output-dir {OUT}/E96_kern_a";;
    e96-kern-b)  echo "e96_spikefinder_arms.py --only kernels --set 'datasets=(6, 7, 8, 9, 10)' --output-dir {OUT}/E96_kern_b";;
    e96-nets)    echo "e96_spikefinder_arms.py --only nets --output-dir {OUT}/E96_nets";;
    # E97 (25 Nov 2026; registry E97.json): the pair-state kernel on real calcium, E96's data, splits and sizes.
    e97-kern-a)  echo "e97_spikefinder_pair.py --only kernels --set 'datasets=(1, 2, 3)' --output-dir {OUT}/E97_kern_a";;
    e97-kern-b)  echo "e97_spikefinder_pair.py --only kernels --set 'datasets=(4, 5, 6, 7)' --output-dir {OUT}/E97_kern_b";;
    e97-kern-c)  echo "e97_spikefinder_pair.py --only kernels --set 'datasets=(8, 9, 10)' --output-dir {OUT}/E97_kern_c";;
    # E97 amendment A1 (30 Nov 2026): only the 34 cells that failed (experiments/e97_rerun_cells.txt), after the log_k2 fix.
    e97-rerun)   echo "e97_spikefinder_pair.py --only kernels --set 'rerun=True' --output-dir {OUT}/E97_kern_rerun";;
    # E99 (30 Nov 2026; registry E99.json + amendments A1, A2): the synthetic-calcium ladder. The oracle job writes the cached
    # bundles that every kernel/net job reads (--set bundle_dir); run e99-oracle first and pass its id with --after.
    e99-oracle)  echo "e99_calcium_ladder.py --only oracle --output-dir {OUT}/E99_oracle";;
    e99-check)   echo "e99_calcium_ladder.py --only check --output-dir {OUT}/E99_check";;
    e99-kern-R0|e99-kern-R1|e99-kern-R2|e99-kern-R4|e99-kern-R5)
                 r=${1##*-}; echo "e99_calcium_ladder.py --only kernels --set \"rungs=('$r',)\" --set bundle_dir=\"'{OUT}/E99_oracle/bundles'\" --output-dir {OUT}/E99_kern_$r";;
    e99-nets-R0|e99-nets-R1|e99-nets-R2|e99-nets-R4|e99-nets-R5)
                 r=${1##*-}; echo "e99_calcium_ladder.py --only nets --set \"rungs=('$r',)\" --set bundle_dir=\"'{OUT}/E99_oracle/bundles'\" --output-dir {OUT}/E99_nets_$r";;
    # E98 (26 Nov 2026; registry E98.json): the DNA hairpin extension (optical trap), kernels vs networks, n = 16-256.
    e98-kern)    echo "e98_hairpin.py --only kernels --output-dir {OUT}/E98_kern";;
    e98-nets)    echo "e98_hairpin.py --only check,ref,nets --output-dir {OUT}/E98_nets";;
    # E105 (29 Nov 2026; registry E105.json): neural kernels on fractional Gaussian noise. One directory per job (N-27).
    # The four nk2 jobs are the slow ones (a pair-grid M-step takes 11 s): split by n, width and d.
    e105-nk2-a)  echo "e105_fgn_kernels.py --only arms --set 'only_arms=\"nk2_h32\"' --set 'only_d=\"32\"' --set 'only_n=\"128,512\"' --output-dir {OUT}/E105_nk2_a";;
    e105-nk2-b)  echo "e105_fgn_kernels.py --only arms --set 'only_arms=\"nk2_h32\"' --set 'only_d=\"32\"' --set 'only_n=\"2048,8192\"' --output-dir {OUT}/E105_nk2_b";;
    e105-nk2-c)  echo "e105_fgn_kernels.py --only arms --set 'only_arms=\"nk2_h16\"' --output-dir {OUT}/E105_nk2_c";;
    e105-nk2-d)  echo "e105_fgn_kernels.py --only arms --set 'only_arms=\"nk2_h32\"' --set 'only_d=\"16,64\"' --output-dir {OUT}/E105_nk2_d";;
    e105-nk1-a) echo "e105_fgn_kernels.py --only arms --set 'only_arms=\"nk1_h32\"' --set 'only_d=\"32\"' --set 'only_n=\"128,512,2048\"' --output-dir {OUT}/E105_nk1_a";;
    e105-nk1-b) echo "e105_fgn_kernels.py --only arms --set 'only_arms=\"nk1_h32\"' --set 'only_d=\"32\"' --set 'only_n=\"8192\"' --output-dir {OUT}/E105_nk1_b";;
    e105-nk1-c) echo "e105_fgn_kernels.py --only arms --set 'only_arms=\"nk1_h32\"' --set 'only_d=\"16,64\"' --output-dir {OUT}/E105_nk1_c";;
    e105-nk1-h16) echo "e105_fgn_kernels.py --only arms --set 'only_arms=\"nk1_h16\"' --output-dir {OUT}/E105_nk1_h16";;
    e105-nk1-h64a) echo "e105_fgn_kernels.py --only arms --set 'only_arms=\"nk1_h64\"' --set 'only_n=\"512\"' --output-dir {OUT}/E105_nk1_h64a";;
    e105-nk1-h64b) echo "e105_fgn_kernels.py --only arms --set 'only_arms=\"nk1_h64\"' --set 'only_n=\"2048\"' --output-dir {OUT}/E105_nk1_h64b";;
    e105-misc) echo "e105_fgn_kernels.py --only arms --set 'only_arms=\"mix_clean,floor1,floor2\"' --output-dir {OUT}/E105_misc";;
    e105-base-a) echo "e105_fgn_kernels.py --only arms --set 'only_arms=\"first,pair\"' --output-dir {OUT}/E105_base_a";;
    e105-base-b) echo "e105_fgn_kernels.py --only arms --set 'only_arms=\"window,mlp\"' --output-dir {OUT}/E105_base_b";;
    # E107 part A (1 Dec 2026; registry E107.json): the window CNN radius ladder on fGn, one job per radius, plus the G2 check.
    e107-r16)    echo "e107_order_ladder.py --only radius --set 'only_radius=\"16\"' --output-dir {OUT}/E107_r16";;
    e107-r8)     echo "e107_order_ladder.py --only radius --set 'only_radius=\"8\"' --output-dir {OUT}/E107_r8";;
    e107-r2)     echo "e107_order_ladder.py --only radius --set 'only_radius=\"2\"' --output-dir {OUT}/E107_r2";;
    e107-r1)     echo "e107_order_ladder.py --only radius --set 'only_radius=\"1\"' --output-dir {OUT}/E107_r1";;
    # E107 part B (amended 22 Dec 2026): the three-lag neural kernel, G4 grid check and 80 nk3 cells, one job.
    e107-nk3)    echo "e107_partb_nk3.py --output-dir {OUT}/E107_nk3";;
    e107-check)  echo "e107_order_ladder.py --only radius --set 'radii=(4,)' --set 'sizes_a=(2048,)' --set 'hurst=(0.8,)' --set 'seeds=(0, 1)' --output-dir {OUT}/E107_check";;
    # E108 (6 Dec 2026; registry E108.json): E03's transformer on E83's fGn (Figure 7), 48 cells, one 16-CPU job.
    e108)        echo "e108_fgn_transformer.py --only arms --output-dir {OUT}/E108";;
    # E109 (9 Dec 2026; registry E109.json): generation + length transfer with the paper's models; one folder per job.
    e109-synth)  echo "e109_generation_paper.py --set \"datasets=('laplace', 'field')\" --output-dir {OUT}/E109_synth";;
    e109-real)   echo "e109_generation_paper.py --set \"datasets=('calcium', 'hairpin')\" --output-dir {OUT}/E109_real";;
    e109-ala)    echo "e109_generation_paper.py --set \"datasets=('alanine',)\" --output-dir {OUT}/E109_ala";;
    # E110-E112 (10 Dec 2026; registries E110-E112.json): long sequences, position-dependent kernels, conditional
    # generation. One output folder per job (N-27); the readers glob outputs/hpc_E11x_*.
    e110-laplace|e110-field|e110-hairpin|e110-calcium|e110-alanine)
      local ds=${1#e110-}
      echo "e110_long_sequences.py --set \"datasets=('$ds',)\" --output-dir {OUT}/E110_$ds";;
    e111-stationary|e111-drift10|e111-switch05|e111-periodic8|e111-periodic12)
      local cell=${1#e111-}
      echo "e111_position_kernels.py --only bundles,arms --set \"cells=('$cell',)\" --output-dir {OUT}/E111_$cell";;
    e112-synth)  echo "e112_conditional_generation.py --set \"datasets=('laplace', 'field')\" --output-dir {OUT}/E112_synth";;
    e112-real)   echo "e112_conditional_generation.py --set \"datasets=('hairpin', 'calcium')\" --output-dir {OUT}/E112_real";;
    # E113 (12 Dec 2026; registry E113.json): E30's mixture and MDN refitted with their kernels kept (the families figure).
    e113)        echo "e113_kernel_shapes.py --only fit,densities --output-dir {OUT}/E113";;
    # E115 (12 Dec 2026; registry E115.json): the MDN with C chosen on validation. One output directory per job (N-27).
    # hairpin and calcium cells take 1-3 h each: MSD_HPC_PARTITION=compute MSD_HPC_TIME=3-00:00:00.
    e115-laplace) echo "e115_mdn_components.py --only laplace --output-dir {OUT}/E115_laplace";;
    e115-hairpin) echo "e115_mdn_components.py --only hairpin --output-dir {OUT}/E115_hairpin";;
    e115-calcium) echo "e115_mdn_components.py --only calcium --output-dir {OUT}/E115_calcium";;
    # E117-E119 (13 Dec 2026; registries E117-E119.json): memorization over training time, Table 1 at d = 128, the
    # fair length test. One output directory per job (N-27). E118 calcium: MSD_HPC_PARTITION=compute MSD_HPC_TIME=3-00:00:00.
    e117-laplace) echo "e117_memorization_dynamics.py --only laplace --output-dir {OUT}/E117_laplace";;
    e117-hairpin) echo "e117_memorization_dynamics.py --only hairpin --output-dir {OUT}/E117_hairpin";;
    e120-laplace) echo "e120_nn_distributions.py --only laplace --output-dir {OUT}/E120_laplace";;
    e120-hairpin) echo "e120_nn_distributions.py --only hairpin --output-dir {OUT}/E120_hairpin";;
    e120-dyn-laplace) echo "e120_nn_distributions.py --only laplace_dyn --output-dir {OUT}/E120_dyn_laplace";;
    e120-dyn-hairpin) echo "e120_nn_distributions.py --only hairpin_dyn --output-dir {OUT}/E120_dyn_hairpin";;
    e120-dyn-hairpin-k) echo "e120_nn_distributions.py --only hairpin_dyn --set \"arms=('kernel',)\" --output-dir {OUT}/E120_dyn_hairpin_k";;
    e120-dyn-hairpin-nets) echo "e120_nn_distributions.py --only hairpin_dyn --set \"arms=('transformer', 'window', 'mlp')\" --output-dir {OUT}/E120_dyn_hairpin_nets";;
    e121-laplace) echo "e120_nn_distributions.py --only laplace_dyn --set \"sizes={'laplace': (128, 512, 2048), 'hairpin': (64, 256)}\" --output-dir {OUT}/E121_laplace";;
    e121-hairpin-k) echo "e120_nn_distributions.py --only hairpin_dyn --set \"sizes={'laplace': (128, 512, 2048), 'hairpin': (64, 256)}\" --set \"arms=('kernel',)\" --output-dir {OUT}/E121_hairpin_k";;
    e121-hairpin-nets) echo "e120_nn_distributions.py --only hairpin_dyn --set \"sizes={'laplace': (128, 512, 2048), 'hairpin': (64, 256)}\" --set \"arms=('transformer', 'window', 'mlp')\" --output-dir {OUT}/E121_hairpin_nets";;
    # E122 (16 Dec 2026; registry E122.json): sample-split and U-turn tests. hairpin kernels ~19 h: MSD_HPC_PARTITION=compute.
    e122-laplace-k) echo "e122_sample_split.py --only laplace --set \"arms=('kernel',)\" --output-dir {OUT}/E122_laplace_k";;
    e122-laplace-nets) echo "e122_sample_split.py --only laplace --set \"arms=('transformer', 'window', 'mlp')\" --output-dir {OUT}/E122_laplace_nets";;
    e122-hairpin-k) echo "e122_sample_split.py --only hairpin --set \"arms=('kernel',)\" --output-dir {OUT}/E122_hairpin_k";;
    e122-hairpin-nets) echo "e122_sample_split.py --only hairpin --set \"arms=('transformer', 'window', 'mlp')\" --output-dir {OUT}/E122_hairpin_nets";;
    # E123 (16 Dec 2026; registry E123.json): smFRET of Hsp90, data in ~/msd-icml/data/zenodo-7273266-hsp90-smfret.
    e123-kern)   echo "e123_smfret.py --only check,kernels --output-dir {OUT}/E123_kern";;
    e123-nets)   echo "e123_smfret.py --only check,ref,nets --output-dir {OUT}/E123_nets";;
    e124)        echo "e124_end_prior.py --only laplace --output-dir {OUT}/E124";;
    e124-hairpin) echo "e124_end_prior.py --only hairpin --output-dir {OUT}/E124_hairpin";;
    # E127 (16 Dec 2026; registry E127.json): fGn near H = 1/2, one job per H and one check job (N-27).
    e127-h035)    echo "e127_fgn_near_half.py --only arms --set \"hurst=(0.35,)\" --output-dir {OUT}/E127_h035";;
    e127-h040)    echo "e127_fgn_near_half.py --only arms --set \"hurst=(0.4,)\" --output-dir {OUT}/E127_h040";;
    e127-h045)    echo "e127_fgn_near_half.py --only arms --set \"hurst=(0.45,)\" --output-dir {OUT}/E127_h045";;
    e127-h055)    echo "e127_fgn_near_half.py --only arms --set \"hurst=(0.55,)\" --output-dir {OUT}/E127_h055";;
    e127-h065)    echo "e127_fgn_near_half.py --only arms --set \"hurst=(0.65,)\" --output-dir {OUT}/E127_h065";;
    e127-check)   echo "e127_fgn_near_half.py --only check --output-dir {OUT}/E127_check";;
    # E145 (26 Dec 2026; registry E145.json): Figure 5's networks at every H, one job, and the check on another node type.
    e145)         echo "e145_fgn_nets_at_best.py --only nets --output-dir {OUT}/E145";;
    e145-check)   echo "e145_fgn_nets_at_best.py --only check --output-dir {OUT}/E145_check";;
    # E146 (26 Dec 2026; registry E146.json): the hairpin, calcium, hybrid and memorization networks with averaged weights,
    # one job per part (needs the hairpin and Spikefinder data on the cluster).
    e146-nets)    echo "e146_nets_averaged.py --only ref,nets --output-dir {OUT}/E146_nets";;
    e146-hybrid)  echo "e146_nets_averaged.py --only hybrid --output-dir {OUT}/E146_hybrid";;
    e146-memo)    echo "e146_nets_averaged.py --only memo --output-dir {OUT}/E146_memo";;
    e146-check)   echo "e146_nets_averaged.py --only check --output-dir {OUT}/E146_check";;
    # E147 (26 Dec 2026; registry E147.json): every network of the paper. prep on the CPU, then train on a GPU partition with
    # MSD_HPC_GRES=gpu:1 MSD_HPC_VENV=venv-cuda; several e147-train jobs may share the folder (stacks are claimed by lock
    # files; MSD_JOB_ENV sets MSD_STOP_AT, after which no new stack is started); then merge and rescore on the CPU.
    e147-prep)    echo "e147_paper_nets.py --only prep --output-dir {OUT}/E147";;
    e147-train)   echo "e147_paper_nets.py --only train --output-dir {OUT}/E147";;
    e147-end)     echo "e147_paper_nets.py --only merge,rescore --output-dir {OUT}/E147";;
    # E147x: the budget rule. The points of experiments/e147_extension.json, trained longer; {OUT}/E147x/bundles is a
    # link to E147's bundles, made by hand before the first job.
    e147x-train)  echo "e147_paper_nets.py --only train --set \"extend='experiments/e147_extension.json'\" --output-dir {OUT}/E147x";;
    e147x-end)    echo "e147_paper_nets.py --only merge,rescore --set \"extend='experiments/e147_extension.json'\" --output-dir {OUT}/E147x";;
    # E156 (28 Dec 2026; registry E156.json): BiGRU, TCN and U-Net on both synthetic chains, in E147's code; {OUT}/E156/bundles
    # is a link to E147's bundles, made by hand before the first job.
    e156-train)   echo "e147_paper_nets.py --only train --set \"extend='experiments/e156_points.json'\" --output-dir {OUT}/E156";;
    e156-end)     echo "e147_paper_nets.py --only merge,rescore --set \"extend='experiments/e156_points.json'\" --output-dir {OUT}/E156";;
    # E148 (26 Dec 2026; registry E148.json): E147's chosen networks on longer sequences, generation, gaps and forecasts.
    # MSD_E147_DIR is E147's folder on the cluster when it belongs to another deployment.
    e148)         echo "e148_paper_length_gen.py --set \"e147='${MSD_E147_DIR:-$DEFAULT_E147}'\" --output-dir {OUT}/E148";;
    # E149 (26 Dec 2026; registry E149.json): timings on one CPU thread; submit with MSD_HPC_EXCLUSIVE=1.
    e149)         echo "e149_net_timing.py --output-dir {OUT}/E149";;
    # E150 (26 Dec 2026; registry E150.json): divergence at every checkpoint with averaged weights; CPU, 12 workers.
    e150)         echo "e150_memorization_averaged.py --output-dir {OUT}/E150";;
    # E151 (26 Dec 2026; registry E151.json): near-copies at the selected checkpoint; after E147, MSD_E147_DIR as for e148.
    e151)         echo "e151_copies_selected.py --set \"e147='${MSD_E147_DIR:-$DEFAULT_E147}'\" --output-dir {OUT}/E151";;
    # E152 (26 Dec 2026; registry E152.json): the paper's EM kernels, repaired and run long enough; one job on a GPU node with
    # MSD_HPC_GRES=gpu:1 MSD_HPC_VENV=venv-cuda, several workers per GPU (needs the hairpin and Spikefinder data).
    e152)         echo "e152_em_kernels.py --output-dir {OUT}/E152";;
    # its small parts in the 1-hour GPU queue (every fit there takes under 40 min; each part has its own cells and csv)
    e152-a)       echo "e152_em_kernels.py --only clean,curves,temps --output-dir {OUT}/E152";;
    e152-b)       echo "e152_em_kernels.py --only shapes --output-dir {OUT}/E152";;
    e152-c)       echo "e152_em_kernels.py --only hairpin,calcium --output-dir {OUT}/E152";;
    # main in the same queue (27 Dec, timed: six of the largest fits share a GPU at 0.39 s per iteration, 42 min; sixteen do not fit in an hour).
    # Streams never share a merged csv (N-27): own folders whose cells/ and kernels/ are links to E152's; a last full `e152` run writes the csvs.
    e152-big[0-3]) local k=${1#e152-big}
      echo "e152_em_kernels.py --only main --set \"main_sizes={32:(32768,),128:(8192,)}\" --set \"main_seeds=($((2*k)),$((2*k+1)))\" --output-dir {OUT}/E152_big$k";;
    e152-rest[01]) local k=${1#e152-rest}
      echo "e152_em_kernels.py --only main --set \"main_sizes={32:(32,128,512,2048,8192),128:(32,128,512,2048)}\" --set \"main_seeds=($((4*k)),$((4*k+1)),$((4*k+2)),$((4*k+3)))\" --output-dir {OUT}/E152_rest$k";;
    # the two slowest small parts by halves of the seeds, side by side (28 Dec); same folders-with-links rule
    e152-shapes[01]) local k=${1#e152-shapes}
      echo "e152_em_kernels.py --only shapes --set \"shape_seeds=($(seq -s, $((8*k)) $((8*k+7)) | sed 's/,$//'))\" --output-dir {OUT}/E152_shapes$k";;
    e152-calcium[01]) local k=${1#e152-calcium}
      echo "e152_em_kernels.py --only calcium --set \"calcium_seeds=($((2*k)),$((2*k+1)))\" --output-dir {OUT}/E152_calcium$k";;
    # E153 (26 Dec 2026; registry E153.json): the alanine kernel's training budget; one GPU, several workers (needs the clips).
    e153)         echo "e153_alanine_budget.py --output-dir {OUT}/E153";;
    # E154 (27 Dec 2026; registry E154.json): the kernel arms of the length, generation and forecast figures; CPU; MSD_E152_DIR and
    # MSD_E153_DIR are the folders of E152 and E153 on the cluster (submit after E152's last job).
    e154)         echo "e154_kernel_figures.py --set \"e152='${MSD_E152_DIR:?}'\" --set \"e153='${MSD_E153_DIR:?}'\" --output-dir {OUT}/E154";;
    # E155 (27 Dec, registry E155.json): the general correction; fgn needs nothing, the rest E152's folder
    e155-fgn)     echo "e155_autocorr_correction.py --only fgn --output-dir {OUT}/E155";;
    # the same cells in two jobs of 8 cores (own csv each, cells/ linked to E155's); e155-fgn afterwards writes fgn.csv from all of them
    e155-far)     echo "e155_autocorr_correction.py --only fgn --set \"hurst=(0.3,0.35,0.65,0.7,0.8,0.9)\" --output-dir {OUT}/E155_far";;
    e155-near)    echo "e155_autocorr_correction.py --only fgn --set \"hurst=(0.4,0.45,0.5,0.55,0.6)\" --output-dir {OUT}/E155_near";;
    e155-rest)    echo "e155_autocorr_correction.py --only rest --set \"e152='${MSD_E152_DIR:?}'\" --output-dir {OUT}/E155";;
    # E126 (16 Dec 2026; registry E126.json): Figure 17 for every seed, from the saved models.
    e126)         echo "e126_generation_seeds.py --output-dir {OUT}/E126";;
    # E128 (16 Dec 2026; registry E128.json): the hairpin at 16 forces, one job (Giovanni: do not split jobs); 3-day partition.
    e128-check)   echo "e128_hairpin_forces.py --only check --set \"forces=(12.35, 12.55, 12.59, 12.77, 12.81, 13.02, 13.03, 13.2, 13.24, 13.25, 13.43, 13.44, 13.69, 13.94, 14.19, 14.41)\" --output-dir {OUT}/E128_check";;
    e128)         echo "e128_hairpin_forces.py --only cells --set \"forces=(12.35, 12.55, 12.59, 12.77, 12.81, 13.02, 13.03, 13.2, 13.24, 13.25, 13.43, 13.44, 13.69, 13.94, 14.19, 14.41)\" --output-dir {OUT}/E128";;
    # E125 (16 Dec 2026; registry E125.json): Marc's experiment, every dataset in one job (Giovanni: do not split jobs).
    e125)         echo "e125_marc_hairpin.py --output-dir {OUT}/E125";;
    # E129 (16 Dec 2026; registry E129.json): Marc's comparison on fGn near 1/2 and calcium, one job.
    e129)         echo "e129_marc_benchmarks.py --output-dir {OUT}/E129";;
    # E130 (20 Dec 2026; registry E130.json): E93's stalled clean fits with fresh_on_reject, and the kernel sampler's
    # first site from N(0, 1) for E120's memorization and E126's generation cells; one job, every cell in one pool.
    e130)         echo "e130_reruns.py --only all --output-dir {OUT}/E130";;
    # E131-E133 (20 Dec 2026; registries E131-E133.json): the calcium sampler's start, the linear global correction,
    # direct against diffusion fit near H = 1/2 (exact targets and n sweep); one job each.
    e131)         echo "e131_calcium_sampler.py --output-dir {OUT}/E131";;
    e132)         echo "e132_linear_correction.py --output-dir {OUT}/E132";;
    e133)         echo "e133_fit_targets.py --output-dir {OUT}/E133";;
    # E135-E136 (21 Dec 2026; registries E135-E136.json): three fits of the kernel on fGn 0.4-0.6, least-squares
    # linear corrections of E129's kernels; one job each.
    e135)         echo "e135_three_fits.py --output-dir {OUT}/E135";;
    e136)         echo "e136_least_squares_correction.py --output-dir {OUT}/E136";;
    e137)         echo "e137_global_correctors.py --output-dir {OUT}/E137";;
    # E138 (21 Dec 2026; registry E138.json): calcium hybrids refitted, generation and memorization, one job;
    # e138-smoke = the --quick run in its own directory, to compare with the laptop before the main job.
    e138)         echo "e138_calcium_hybrid_gen_mem.py --output-dir {OUT}/E138";;
    e138-smoke)   echo "e138_calcium_hybrid_gen_mem.py --quick --output-dir {OUT}/E138_smoke";;
    # E104 (amended 22 Dec 2026; registry E104.json): calcium noise-level estimators, one job (needs the Spikefinder data).
    e104)         echo "e104_sigma_estimator.py --output-dir {OUT}/E104";;
    # E103 (amended 22 Dec 2026; registry E103.json): vector state per site, reference + arms, one job.
    e103)         echo "e103_dim_scaling.py --output-dir {OUT}/E103";;
    # E102 (amended 22 Dec 2026; registry E102.json): order-p chains, dense grid ladder vs order-q HMM, one job.
    e102)         echo "e102_order_scaling.py --output-dir {OUT}/E102";;
    # E102 again (23 Dec 2026): the same code in one job on one node, as the amended G2 asks. The 6 h jobs into E102/ time
    # out on the order-3 references (5 h 59 min per cell) and split the timings over nodes.
    e102-one)     echo "e102_order_scaling.py --output-dir {OUT}/E102_one";;
    # E101 (amended 22 Dec 2026; registry E101.json): 2-D latent calcium state, synthetic and real, one job.
    e101)         echo "e101_latent_two_state.py --output-dir {OUT}/E101";;
    # E100 (amended 16 Dec 2026; registry E100.json): kernel plus residual on fGn, hairpin and calcium, one job.
    e100)         echo "e100_calcium_residual.py --output-dir {OUT}/E100";;
    e118-synth)   echo "e118_table1_d128.py --only synth --output-dir {OUT}/E118_synth";;
    e118-hairpin) echo "e118_table1_d128.py --only hairpin --output-dir {OUT}/E118_hairpin";;
    e118-calcium-a) echo "e118_table1_d128.py --only calcium --set \"calcium_sets=(1, 2, 3, 4, 5)\" --output-dir {OUT}/E118_calcium_a";;
    e118-calcium-b) echo "e118_table1_d128.py --only calcium --set \"calcium_sets=(6, 7, 8, 9, 10)\" --output-dir {OUT}/E118_calcium_b";;
    e119-synth)   echo "e119_fair_length.py --set \"datasets=('laplace', 'field')\" --output-dir {OUT}/E119_synth";;
    e119-real)    echo "e119_fair_length.py --set \"datasets=('hairpin', 'calcium', 'alanine')\" --output-dir {OUT}/E119_real";;
    # E106 (1 Dec 2026; registry E106.json): first-order chains as latent video. One output directory per job (N-27).
    # prep/kern/tfm on CPU partitions; unet-a/-b on a GPU (MSD_HPC_GRES=gpu:1, MSD_HPC_VENV=venv-cuda, MSD_HPC_WORKERS=8).
    e106-prep)    echo "e106_real_chains.py --only check,oracle,ref --set torch_threads=8 --output-dir {OUT}/E106_prep";;
    e106-kern-1d) echo "e106_real_chains.py --only kernels --set \"datasets=('hairpin', 'colloid')\" --output-dir {OUT}/E106_kern_1d";;
    e106-kern-2d) echo "e106_real_chains.py --only kernels --set \"datasets=('synth', 'alanine')\" --output-dir {OUT}/E106_kern_2d";;
    e106-tfm)     echo "e106_real_chains.py --only nets --set \"nets=('tfm_rel', 'tfm_abs')\" --output-dir {OUT}/E106_tfm";;
    e106-unet-a)  echo "e106_real_chains.py --only nets --set \"nets=('unet',)\" --set \"datasets=('synth', 'alanine')\" --set device=\"'cuda'\" --output-dir {OUT}/E106_unet_a";;
    e106-unet-b)  echo "e106_real_chains.py --only nets --set \"nets=('unet',)\" --set \"datasets=('hairpin', 'colloid')\" --set device=\"'cuda'\" --output-dir {OUT}/E106_unet_b";;
    e90)         echo "e86_em_large_n.py --only mixture,energy --set 'sizes=(8192,)' --set 'em_checkpoints=(10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800, 1200, 1600, 2400, 3200, 4800)' --set 'ladder=(10, 20, 40, 60, 80, 120, 160, 220, 300, 400, 600, 800, 1200, 1600, 2400, 3200, 4800, 7200)' --output-dir {OUT}/E90_n8192";;
    e91-r0)      echo "e58_clean_kernel.py --only kernels --set \"cells=('laplace', 'T0.3_h1_L32')\" --set \"kernel_arms=('energy_h16',)\" --set energy_fresh=True --set \"only_pairs_csv='outputs/E91_list/stalled.csv'\" --output-dir {OUT}/E91_r0";;
    # E92 (20 Nov 2026): memorization in generation, one job per data set.
    e92-laplace) echo "e92_memorization.py --only gen --set \"data=('laplace',)\" --output-dir {OUT}/E92_laplace";;
    e92-field)   echo "e92_memorization.py --only gen --set \"data=('T0.3_h1_L32',)\" --output-dir {OUT}/E92_field";;
    # E68 (7 Nov 2026, registry E68.json): one job per non-stationary cell, bundles cached in the job's own directory;
    # the dev-seed timing apart (N-27).
    e68-timing)  echo "e68_nonstationary.py --only timing --output-dir {OUT}/E68_timing";;
    e68-stationary|e68-drift05|e68-drift10|e68-switch025|e68-switch05)
      local cell=${1#e68-}
      echo "e68_nonstationary.py --only bundles,arms --set \"cells=('$cell',)\" --output-dir {OUT}/E68_$cell";;
    e57-kern-*|e57-nets-*)
      local rest=${1#e57-}; local part=${rest%%-*}; local chain=${rest#*-}; local only=nets extra=""
      if [[ $part == kern ]]; then
        only=kernels; extra="--set energy_winners=\"'{OUT}/../${MSD_E56_TAG:-001ae38-20261030T081448Z}/E56_dev/winners.json'\""
      fi
      echo "e57_chain_families.py --only $only --set \"chains=('$chain',)\" $extra --output-dir {OUT}/E57_${part}_$chain";;
    *) echo "unknown experiment $1" >&2; exit 2;;
  esac
}
submit_one() {
  local name=$1 dep=${2:-}
  local cmd; cmd=$(cmd_for "$name"); cmd=${cmd//\{OUT\}/\$HOME/$MSD_OUT}
  local depflag=""; [[ -n "$dep" ]] && depflag="--dependency=${MSD_HPC_DEP:-afterok}:$dep"     # dep may be "id1:id2"
  # --workers only for drivers whose source declares it: the serial oracle ladders (e01, e07)
  # do not, and passing it to them failed E07b at launch on 18 Sep (argparse: unrecognized
  # arguments). Decided here, at submission, from the driver's own source.
  local driver=${cmd%% *} workers_flag='' cpus=$CPUS
  if grep -q -- '"--workers"' "experiments/$driver"; then workers_flag="--workers ${WORKERS_CAP:-\$SLURM_CPUS_PER_TASK}"; else cpus=${MSD_HPC_SERIAL_CPUS:-4}; fi
  local gres_line=''; [[ -n "$GRES" ]] && gres_line="#SBATCH --gres=$GRES"
  # MSD_HPC_EXCLUSIVE=1 demands the whole node. REQUIRED for any wall-clock experiment:
  # on 28-29 Sep e27-cost-big shared cnode07 with ten 16-cpu fitting jobs and measured the
  # 400-step reverse SDE at 431 ms/seq against 200 ms/seq on a quieter run of the SAME
  # cell, which inflated the headline ratio from 1138x to 2392x. Contention hits 400
  # sequential network evaluations far harder than a handful of BLAS calls, so it does not
  # cancel in the ratio -- it flatters us. See NEGATIVE_RESULTS N-29.
  local excl_line=''; [[ -n "${MSD_HPC_EXCLUSIVE:-}" ]] && excl_line='#SBATCH --exclusive'
  # MSD_HPC_QOS=stud: the student partition (gnode01-04) admits only its own QoS (AllowQos=stud);
  # without the flag sbatch rejects the job there. Added 3 Oct 2026 for E33's rerun, and found
  # useless for it: the stud QoS caps a user at 8 cpus, 2 jobs and 24 h (sacctmgr show qos stud),
  # so a 96-cell shard does not fit. Fine for small jobs.
  local qos_line=''; [[ -n "${MSD_HPC_QOS:-}" ]] && qos_line="#SBATCH --qos=$MSD_HPC_QOS"
  local gpu_env_line=''; [[ -n "$GRES" ]] && gpu_env_line="source \$HOME/$MSD_SRC/hpc/icml_gpu_env.sh"
  local jid
  jid=$(ssh -o BatchMode=yes "$MSD_HPC_HOST" "sbatch --parsable $depflag" <<SB
#!/bin/bash
#SBATCH --job-name=msd-$name
#SBATCH --partition=$PART
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=$cpus --mem=$MEM --time=$TIME
#SBATCH --propagate=NONE
$excl_line
$qos_line
$gres_line
#SBATCH --output=$RHOME/$MSD_HPC_ROOT/logs/%x_%j.out --error=$RHOME/$MSD_HPC_ROOT/logs/%x_%j.err
set -euo pipefail
# The login shell carries RLIMIT_CPU = 600 s. Without --propagate=NONE SLURM hands that
# limit to every process in the job, which kills a multi-worker run partway through with
# 'CPU time limit exceeded' (E05, 15 Sep) or leaves the job holding an idle node (E06b).
ulimit -t unlimited 2>/dev/null || true
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS VECLIB_MAXIMUM_THREADS=$THREADS
# A GPU job needs the CUDA 12.4 pin and libnvrtc on the library path, or cupy's device probe
# fails -- selectively, depending on whether torch was imported first, which is how job 669334
# produced a CPU-only cost table from a working H200. Sourced here so it cannot be forgotten.
$gpu_env_line
# MSD_JOB_ENV: extra exports baked into the job body at submission time (e.g.
# "export E24_REQUIRE_GPU=1" to make a GPU job fail closed).
${MSD_JOB_ENV:-}
export PYTHONPATH=\$HOME/$MSD_SRC/src
cd \$HOME/$MSD_SRC/experiments
echo "start=\$(date -Is) host=\$(hostname) job=\$SLURM_JOB_ID cpus=\$SLURM_CPUS_PER_TASK"; cat ../REVISION
\$HOME/$MSD_HPC_ROOT/$VENV/bin/python $cmd $workers_flag
echo "done=\$(date -Is)"
SB
)
  echo "$name -> job $jid (partition $PART, $cpus cpus, dep=${dep:-none})"; LAST_JOB=$jid
}
case "$WHAT" in
  all)
    submit_one e02a "$AFTER"; J_E02A=$LAST_JOB
    submit_one e09 "$AFTER"
    submit_one e03-screen "$AFTER"; J_SCREEN=$LAST_JOB
    submit_one e03-confirm "$J_SCREEN"; J_CONF=$LAST_JOB
    submit_one e03-matched "$J_SCREEN"
    submit_one e03-length "$J_CONF"
    submit_one e06 "$AFTER"; submit_one e02b "$AFTER"; submit_one e08 "$AFTER"
    submit_one e04 "$J_E02A"
    submit_one e05 "$J_E02A:$J_CONF";;
  *) submit_one "$WHAT" "$AFTER";;
esac
