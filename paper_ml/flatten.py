"""Inline the \\input tables of main.tex into one file (Springer asks for a single .tex).

Usage: python3 flatten.py   -> writes main_flat.tex
"""
import re
s = open("main.tex").read()
s = re.sub(r"\\input\{(tables/[A-Za-z0-9_]+\.tex)\}", lambda m: open(m.group(1)).read(), s)
open("main_flat.tex", "w").write(s)
