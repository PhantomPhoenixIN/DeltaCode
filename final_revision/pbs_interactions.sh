#!/usr/bin/env bash
#PBS -N deltacode_interaction
#PBS -q cpuq
#PBS -l select=1:ncpus=1:mem=8gb
#PBS -l walltime=04:00:00
set -euo pipefail
cd "${PBS_O_WORKDIR:?}/final_revision"
export PYTHONPATH="$PWD/../src" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
exec >>"logs/interaction.${CONTRAST:?}.${PBS_JOBID}.log" 2>&1
exec ../.venv-extension-v1/bin/python interactions.py "$CONTRAST"
