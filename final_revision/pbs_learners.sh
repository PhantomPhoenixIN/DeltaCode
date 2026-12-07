#!/usr/bin/env bash
#PBS -N deltacode_learner
#PBS -q cpuq
#PBS -l select=1:ncpus=2:mem=15gb
#PBS -l walltime=06:00:00
set -euo pipefail
cd "${PBS_O_WORKDIR:?}/final_revision"
export PYTHONPATH="$PWD/../src" OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
exec >>"logs/learner.${LEARNER:?}.${FOLD:?}.${PBS_JOBID}.log" 2>&1
exec ../.venv-extension-v1/bin/python learners.py "$LEARNER" "$FOLD"
