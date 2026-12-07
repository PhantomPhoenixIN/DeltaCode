#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
export TEXINPUTS="$root/cache/latex:${TEXINPUTS:-}"
export BSTINPUTS="$root/cache/latex:${BSTINPUTS:-}"
cd "$root/manuscript"
{
    pdflatex -halt-on-error -interaction=nonstopmode main.tex
    bibtex main
    pdflatex -halt-on-error -interaction=nonstopmode main.tex
    pdflatex -halt-on-error -interaction=nonstopmode main.tex
} > "$root/logs/extension_v1_paper.log" 2>&1
