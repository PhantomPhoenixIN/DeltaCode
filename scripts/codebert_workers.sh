#!/usr/bin/env bash
set -uo pipefail
if [[ "$*" == *"codenet_confirmatory/"* ]]; then
    .venv/bin/python - <<'CHECK'
import json
from pathlib import Path
report = json.loads(Path("results/codenet_confirmatory/duplicate_audit/summary.json").read_text())
if report["crossgroup_pairs"]:
    raise SystemExit("Residual clone candidates require grouping review before confirmatory GPU extraction")
CHECK
    if [[ $? != 0 ]]; then exit 1; fi
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
threads=$(( ${OMP_NUM_THREADS:-1} / 2 ))
if (( threads < 1 )); then threads=1; fi
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
export OPENBLAS_NUM_THREADS="$threads" NUMEXPR_NUM_THREADS="$threads"
python=/home/swaminathanj/research_artifacts/NameSem/env/bin/python
"$python" content/files/codebert_pilot.py 256 cuda:0 "$@" > "logs/codebert.256.${PBS_JOBID}.log" 2>&1 &
first=$!
"$python" content/files/codebert_pilot.py 512 cuda:1 "$@" > "logs/codebert.512.${PBS_JOBID}.log" 2>&1 &
second=$!
status=0
wait "$first" || status=1
wait "$second" || status=1
exit "$status"
