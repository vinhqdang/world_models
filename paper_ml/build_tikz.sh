#!/bin/sh
# Compile every TikZ fragment in figs/tikz/fig*.tex to a standalone PDF in figs/ (run from paper_ml/).
set -e
cd "$(dirname "$0")/figs/tikz"
mkdir -p _build
cp ../../sn-jnl.cls _build/
for f in fig*.tex; do
  b=${f%.tex}
  cat > _build/$b.tex <<EOF
\\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}
\\usepackage{amsmath,amssymb}
\\input{../tikzpkgs.tex}
\\pagestyle{empty}
\\begin{document}
\\input{../tikzpre.tex}
\\sbox0{\\input{../$f}}
\\hoffset=0pt \\voffset=0pt \\pdfhorigin=0pt \\pdfvorigin=0pt \\pdfpagewidth=\\dimexpr\\wd0+6pt\\relax
\\pdfpageheight=\\dimexpr\\ht0+\\dp0+6pt\\relax
\\shipout\\vbox{\\kern3pt\\hbox{\\kern3pt\\box0}\\kern3pt}
\\end{document}
EOF
  (cd _build && pdflatex -interaction=nonstopmode $b.tex > $b.stdout || { tail -30 $b.stdout; exit 1; })
  cp _build/$b.pdf ../$b.pdf
done
