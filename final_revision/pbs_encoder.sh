#!/usr/bin/env bash
#PBS -N deltacode_final_encoder
#PBS -q cpuq
#PBS -l select=1:ncpus=2:mem=18gb
#PBS -l walltime=06:00:00
set -euo pipefail
cd "${PBS_O_WORKDIR:?}/final_revision"
export PYTHONPATH="$PWD/../src" OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
exec >>"logs/encoder.${ENCODER:?}.${FOLD:-all}.${PBS_JOBID}.log" 2>&1
if [[ -n ${FOLD:-} ]]; then
    exec ../.venv-extension-v1/bin/python encoder.py "$ENCODER" --seeds "$FOLD"
fi
exec ../.venv-extension-v1/bin/python encoder.py "$ENCODER"
