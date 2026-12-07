#!/usr/bin/env bash
#PBS -N deltacode_sparse
#PBS -q cpuq
#PBS -l select=1:ncpus=2:mem=16gb
#PBS -l walltime=04:00:00
set -euo pipefail
cd "${PBS_O_WORKDIR:?}/final_revision"
export PYTHONPATH="$PWD/../src" OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
exec >>"logs/sparse.${FOLD:?}.${PBS_JOBID}.log" 2>&1
exec ../.venv-extension-v1/bin/python sparse_sensitivity.py "$FOLD"
