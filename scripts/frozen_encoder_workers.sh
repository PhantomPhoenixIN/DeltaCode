#!/usr/bin/env bash
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
python=/home/swaminathanj/research_artifacts/NameSem/env/bin/python
"$python" content/files/frozen_encoder.py "$1" 256 cuda:0 > "logs/$1.256.${PBS_JOBID}.log" 2>&1 &
first=$!
"$python" content/files/frozen_encoder.py "$1" 512 cuda:1 > "logs/$1.512.${PBS_JOBID}.log" 2>&1 &
second=$!
status=0
wait "$first" || status=1
wait "$second" || status=1
exit "$status"
