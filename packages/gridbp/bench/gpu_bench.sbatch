#!/bin/bash
# E-step timings on one node: MODE=torch (batched engine), cupy (the project's per-fit GPU path), pair (two GPUs, one
# process each, same total work as one GPU gets in `torch`). Submit with --export=ALL,MODE=...,TAG=...
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:14:00
set -euo pipefail
cd "$HOME/msd-icml/scratch/gridbp"
source hpc/icml_gpu_env.sh || true
PY="$HOME/msd-icml/venv-cuda/bin/python"
export PYTHONPATH=packages/gridbp/src:src OMP_NUM_THREADS=4
B=packages/gridbp/bench/bench_estep.py
OUT=results/estep_${TAG}_${MODE}.jsonl
mkdir -p results; rm -f "$OUT"
nvidia-smi -L
case "$MODE" in
  torch) $PY $B --device cuda --n 32 512 --grid 101 201 401 --fits 1 8 32 128 --budget-gb 40 --reps 3 --out "$OUT"
         $PY $B --device cuda --n 2048 --grid 401 801 --fits 1 8 32 --budget-gb 40 --reps 2 --out "$OUT" ;;
  cupy)  BP_DEVICE=gpu $PY $B --device cuda --n 32 512 2048 --grid 101 401 --fits 1 --numpy --reps 3 --out "$OUT" ;;
  pair)  for g in 0 1; do
           CUDA_VISIBLE_DEVICES=$g $PY $B --device cuda --n 512 --grid 401 --fits 32 128 --budget-gb 40 --reps 5 --out "${OUT%.jsonl}_gpu$g.jsonl" &
         done; wait ;;
esac
