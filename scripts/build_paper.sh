#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
mkdir -p cache/latex logs
if ! kpsewhich IEEEtran.cls >/dev/null && [[ ! -s cache/latex/IEEEtran.cls ]]; then
    curl -fLsS --retry 2 --max-time 60 https://mirrors.ctan.org/macros/latex/contrib/IEEEtran.zip -o cache/latex/IEEEtran.zip
    unzip -tq cache/latex/IEEEtran.zip
    unzip -jo cache/latex/IEEEtran.zip '*/IEEEtran.cls' '*/IEEEtran.bst' -d cache/latex
fi
export TEXINPUTS="$root/cache/latex:${TEXINPUTS:-}"
export BSTINPUTS="$root/cache/latex:${BSTINPUTS:-}"
cd paper
{
    pdflatex -halt-on-error -interaction=nonstopmode main.tex
    bibtex main
    pdflatex -halt-on-error -interaction=nonstopmode main.tex
    pdflatex -halt-on-error -interaction=nonstopmode main.tex
} > "$root/logs/paper_build.log" 2>&1
