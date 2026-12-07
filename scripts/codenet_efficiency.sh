#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
methods=(codebert_256 codebert_512 graphcodebert_256 graphcodebert_512 unixcoder_256 unixcoder_512 codet5_256 codet5_512)
.venv/bin/python -u content/files/codenet_efficiency.py static
/home/swaminathanj/research_artifacts/NameSem/env/bin/python -u content/files/codenet_efficiency.py "${methods[@]}"
.venv/bin/python -u content/files/codenet_efficiency.py --summarize static "${methods[@]}"
