#!/usr/bin/env bash
#PBS -N dc_next_matched
#PBS -q cpuq
#PBS -l select=1:ncpus=2:mem=18gb
#PBS -l walltime=04:00:00
set -euo pipefail
cd "${PBS_O_WORKDIR:?}/final_revision"
export PYTHONPATH="$PWD:$PWD/../src" OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
exec >>"logs/next_matched.${FOLD:?}.${MODE:-all}.${PBS_JOBID}.log" 2>&1
exec ../.venv-extension-v1/bin/python next_revision/matched.py "$FOLD" --mode "${MODE:-all}"
