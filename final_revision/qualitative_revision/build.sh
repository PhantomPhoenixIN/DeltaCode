#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../manuscript"
root=$(cd ../.. && pwd)
export TEXINPUTS="$root/cache/latex:${TEXINPUTS:-}" BSTINPUTS="$root/cache/latex:${BSTINPUTS:-}"
pdflatex -halt-on-error -interaction=nonstopmode -jobname=DeltaCode_Final_Qualitative_Revised main.tex > ../qualitative_revision/latex_pass1.txt
bibtex DeltaCode_Final_Qualitative_Revised > ../qualitative_revision/bibtex.txt
pdflatex -halt-on-error -interaction=nonstopmode -jobname=DeltaCode_Final_Qualitative_Revised main.tex > ../qualitative_revision/latex_pass2.txt
pdflatex -halt-on-error -interaction=nonstopmode -jobname=DeltaCode_Final_Qualitative_Revised main.tex > ../qualitative_revision/latex_pass3.txt
cp DeltaCode_Final_Qualitative_Revised.pdf "$root/paper/DeltaCode_Final_Qualitative_Revised.pdf"
