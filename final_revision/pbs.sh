#!/usr/bin/env bash
#PBS -N deltacode_final
#PBS -q cpuq
#PBS -l select=1:ncpus=2:mem=14gb
#PBS -l walltime=05:00:00
set -euo pipefail
cd "${PBS_O_WORKDIR:?}/final_revision"
export PYTHONPATH="$PWD/../src" OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
exec >>"logs/${STAGE:?}.${FOLD:-all}.${PBS_JOBID}.log" 2>&1
case "$STAGE" in
 scale_sensitivity)
    exec ../.venv-extension-v1/bin/python scale_sensitivity.py "$FOLD"
    ;;
 edited_primary)
    exec ../.venv-extension-v1/bin/python lexical_primary.py "$FOLD"
    ;;
 calibration)
    exec ../.venv-extension-v1/bin/python calibration.py "$FOLD"
    ;;
 prediction|lexical)
    if [[ $STAGE == prediction ]]; then
        ../.venv-extension-v1/bin/python prediction.py baselines "$FOLD"
        exec ../.venv-extension-v1/bin/python prediction.py static "$FOLD"
    fi
    exec ../.venv-extension-v1/bin/python prediction.py lexical "$FOLD"
    ;;
 *)
    exec ../.venv-extension-v1/bin/python "$STAGE.py"
    ;;
esac
