#!/usr/bin/env bash
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python=/home/swaminathanj/research_artifacts/NameSem/env/bin/python
results="${DELTACODE_RESULT_DIR:?}"
status=0
for model in unixcoder codet5; do
    for length in 256 512; do
        if [[ -s "$results/${model}_${length}.npz" && -s "$results/${model}_${length}.json" ]]; then
            continue
        fi
        "$python" content/files/frozen_encoder.py "$model" "$length" cuda:0 \
            > "logs/$model.$length.${PBS_JOBID}.log" 2>&1 || status=1
    done
done
exit "$status"
