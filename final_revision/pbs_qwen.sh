#!/usr/bin/env bash
#PBS -N deltacode_qwen_refit
#PBS -q cpuq
#PBS -l select=1:ncpus=2:mem=12gb
#PBS -l walltime=05:00:00
set -euo pipefail
cd "${PBS_O_WORKDIR:?}/final_revision"
export PYTHONPATH="$PWD/../src" OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
exec >>"logs/qwen.${QWEN_MODEL:?}.${PBS_JOBID}.log" 2>&1
exec ../.venv-extension-v1/bin/python qwen.py "../configs/extension_v1/gpu_workloads/$QWEN_MODEL.json"
