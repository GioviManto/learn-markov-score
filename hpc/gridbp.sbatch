#!/bin/bash
# One process per device (WORKERS=k: k per device, for fits too small to fill one), each pulling the next unclaimed stack. --export=ALL,PLAN=...,OUTDIR=...,HOURS=...,EXTRA=...
# Workers pull stacks from the shared output folder, so submit as many of these as the queue will take.
#SBATCH --ntasks=1
# the login node limits CPU time to 600 s and sbatch passes that limit on unless told not to
#SBATCH --propagate=NONE
set -euo pipefail
cd "${GBP_ROOT:-$HOME/msd-icml/scratch/gridbp}"
source hpc/icml_gpu_env.sh
PY="$HOME/msd-icml/venv-cuda/bin/python"
export PYTHONPATH=packages/gridbp/src:src:experiments
NG=$(nvidia-smi -L | wc -l)
W=${WORKERS:-1}
export OMP_NUM_THREADS=$(( SLURM_CPUS_PER_TASK / (NG * W) ))
[ "$OMP_NUM_THREADS" -ge 1 ] || export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L
fail=0; pids=()
for ((g=0; g<NG; g++)); do for ((k=0; k<W; k++)); do
  CUDA_VISIBLE_DEVICES=$g $PY experiments/${SCRIPT:-e139_kernel_choice.py} --out "$OUTDIR" --plan "$PLAN" --device cuda \
    --max-hours "${HOURS_MAX:-1000}" ${EXTRA:-} &
  pids+=($!)
done; done
for p in "${pids[@]}"; do wait "$p" || fail=1; done
exit $fail
