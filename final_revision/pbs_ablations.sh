#!/usr/bin/env bash
#PBS -N deltacode_ablation
#PBS -q cpuq
#PBS -l select=1:ncpus=1:mem=9gb
#PBS -l walltime=08:00:00
set -euo pipefail
cd "${PBS_O_WORKDIR:?}/final_revision"
export PYTHONPATH="$PWD/../src" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
exec >>"logs/ablation.${LEARNER:?}.${PBS_JOBID}.log" 2>&1
for family in ${FAMILIES:?}; do
  ../.venv-extension-v1/bin/python ablations.py "$family" "$LEARNER"
done
