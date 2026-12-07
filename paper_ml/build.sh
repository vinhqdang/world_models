#!/bin/sh
# Build the manuscript and the supplementary document (run from paper_ml/).
set -e
cd "$(dirname "$0")"
python3 check_fig1.py > /dev/null
python3 make_figs.py > /dev/null
python3 make_tables.py > /dev/null
./build_tikz.sh
for f in main supplementary; do
  [ -f $f.tex ] || continue
  pdflatex -interaction=nonstopmode $f.tex > /dev/null
  bibtex $f > /dev/null || true
  pdflatex -interaction=nonstopmode $f.tex > /dev/null
  pdflatex -interaction=nonstopmode $f.tex > /dev/null
done
python3 flatten.py
