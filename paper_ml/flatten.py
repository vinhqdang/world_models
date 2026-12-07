"""Inline the \\input files of main.tex into one file (Springer asks for a single .tex).

Inlined: the tables (tables/*.tex), the TikZ package and palette files and the TikZ figure
sources (figs/tikz/*.tex, including those used through the \\figin macro).

Usage: python3 flatten.py   -> writes main_flat.tex
"""
import re

def read(p):
    return open(p).read()

s = read("main.tex")
# TikZ figures used through \figin{name}
s = re.sub(r"\\figin\{([A-Za-z0-9_]+)\}",
           lambda m: "\\adjustbox{max width=\\linewidth}{%\n" + read("figs/tikz/%s.tex" % m.group(1)) + "}", s)
# packages, palette, tables
s = re.sub(r"\\input\{((?:tables|figs/tikz)/[A-Za-z0-9_]+\.tex)\}", lambda m: read(m.group(1)), s)
# the macro \figin is no longer used; drop its definition
s = re.sub(r"\\newcommand\{\\figin\}\[1\]\{.*?\}\n", "", s)
open("main_flat.tex", "w").write(s)
