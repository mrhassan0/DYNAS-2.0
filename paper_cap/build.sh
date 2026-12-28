#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
python3 generate_comparison_tables.py
pdflatex -interaction=nonstopmode -halt-on-error paper.tex > build.log
bibtex paper > bibtex.log
pdflatex -interaction=nonstopmode -halt-on-error paper.tex > build.log
pdflatex -interaction=nonstopmode -halt-on-error paper.tex > build.log
(
  cd figures
  pdflatex -interaction=nonstopmode -halt-on-error framework.tex > build.log
)
python3 verify_manuscript.py
