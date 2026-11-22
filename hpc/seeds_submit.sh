#!/usr/bin/env bash
# Submit ONE SLURM job that runs a standalone driver (experiments/<script>) for several seeds in parallel,
# one process per seed, one output directory per seed (never a shared merged file).
#
#   hpc/seeds_submit.sh NAME SCRIPT OUTSUB PARTITION CPUS TIME "0 1 2 3" "extra driver args"
#
# Reads hpc/.last_deploy.env (written by icml_deploy.sh). Each seed s runs
#   python experiments/SCRIPT --out $MSD_OUT/OUTSUB/s<s> --seeds <s> <extra args>
# in the background (at most CPUS at a time); the job waits for all of them. Resumable: the drivers skip the rows
# already in their rows.csv, so resubmitting the same command continues a job that hit its time limit.
# Single-threaded BLAS, absolute paths in the #SBATCH lines, logs under $MSD_HPC_ROOT/logs/ (as icml_submit.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# -eq 8 ]] || { echo "usage: $0 NAME SCRIPT OUTSUB PARTITION CPUS TIME \"seeds\" \"extra args\"" >&2; exit 2; }
NAME=$1; SCRIPT=$2; OUTSUB=$3; PART=$4; CPUS=$5; TIME=$6; SEEDS=$7; EXTRA=$8
source "${MSD_DEPLOY_ENV:-hpc/.last_deploy.env}"
MEM=${MSD_HPC_MEM:-$((CPUS * 3))G}
RHOME=$(ssh -o BatchMode=yes "$MSD_HPC_HOST" 'echo $HOME'); [[ -n "$RHOME" ]] || { echo "cannot resolve remote HOME" >&2; exit 2; }
jid=$(ssh -o BatchMode=yes "$MSD_HPC_HOST" "sbatch --parsable" <<SB
#!/bin/bash
#SBATCH --job-name=msd-$NAME
#SBATCH --partition=$PART
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=$CPUS --mem=$MEM --time=$TIME
#SBATCH --propagate=NONE
#SBATCH --output=$RHOME/$MSD_HPC_ROOT/logs/%x_%j.out --error=$RHOME/$MSD_HPC_ROOT/logs/%x_%j.err
set -uo pipefail
ulimit -t unlimited 2>/dev/null || true
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH=\$HOME/$MSD_SRC/src
cd \$HOME/$MSD_SRC/experiments
echo "start=\$(date -Is) host=\$(hostname) job=\$SLURM_JOB_ID cpus=\$SLURM_CPUS_PER_TASK name=$NAME"; cat ../REVISION
OUT=\$HOME/$MSD_OUT/$OUTSUB
mkdir -p \$OUT
PY=\$HOME/$MSD_HPC_ROOT/venv/bin/python
pids=""
for s in $SEEDS; do
  \$PY $SCRIPT --out \$OUT/s\$s --seeds \$s $EXTRA > \$OUT/s\$s.log 2>&1 &
  pids="\$pids \$!"
done
fail=0
for p in \$pids; do wait \$p || fail=\$((fail+1)); done
echo "done=\$(date -Is) failed_processes=\$fail"
exit \$fail
SB
)
echo "$NAME -> job $jid (partition $PART, $CPUS cpus, $TIME, seeds: $SEEDS)"
