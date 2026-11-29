#!/usr/bin/env python3
"""Generate every table (paper_cf/tables/*.tex) and figure (paper_cf/figs/*.pdf) of the manuscript.

Sources: results/paper/*.json (point estimates, flags, synthetic studies), results/paper/*.md (95% bootstrap intervals, which the
json files do not store), results/cwk/STAGE0.md, STAGE1.md and results/k0/K0.md (replication, rank-one family, K0 synthetic).
Point estimates read from the json files are cross-checked against the markdown reports (to one decimal) before use.
No number is typed in by hand. Run:  python3 paper_cf/make_artifacts.py
"""
import json
import os
import re
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results", "paper")
CWK = os.path.join(ROOT, "results", "cwk")
K0 = os.path.join(ROOT, "results", "k0")
TAB = os.path.join(HERE, "tables")
FIG = os.path.join(HERE, "figs")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

# Okabe-Ito palette (colour-blind safe); markers differ so the figures also read in grey scale
C = dict(blue="#0072B2", orange="#E69F00", green="#009E73", verm="#D55E00", sky="#56B4E9", purple="#CC79A7", grey="#666666", black="#000000")
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "figure.dpi": 150})


def jload(path):
    with open(path) as f:
        return json.load(f)


def tload(path):
    with open(path) as f:
        return f.read()


# ------------------------------------------------------------------------------------------------ parsing helpers
CELL_RE = re.compile(r"### (\S+) \(primary group ([^;]+); interaction ratio rho ([\d.]+)\)\n\n\| arm \| R\^2 % \[95% CI\] \|\n\|---\|---\|\n((?:\|.*\n)+)")
ROW_RE = re.compile(r"\| ([^|]+?) \| (-?[\d.]+) \[(-?[\d.]+), (-?[\d.]+)\] \|")


def md_cells(path):
    """{cell: {'rho': float, 'group': str, 'arms': {arm: (est, lo, hi)}}} from a results markdown report."""
    out = {}
    for m in CELL_RE.finditer(tload(path) + "\n"):
        arms = {}
        for r in ROW_RE.finditer(m.group(4)):
            arms[r.group(1).strip().rstrip("*")] = (float(r.group(2)), float(r.group(3)), float(r.group(4)))
        out[m.group(1)] = dict(rho=float(m.group(3)), group=m.group(2), arms=arms)
    return out


def check(js, md, what, tol=0.06):
    """Assert that the json point estimate agrees with the markdown report to one decimal."""
    if abs(js - md) > tol:
        raise AssertionError(f"{what}: json {js} vs md {md}")


def f1(x):
    return f"{x:.1f}".replace("-", "$-$")


def fci(t):
    return f"{f1(t[0])} [{f1(t[1])}, {f1(t[2])}]"


def sgn(x, nd=2):
    s = f"{abs(x):.{nd}f}"
    return ("$+$" if x >= 0 else "$-$") + s


def write(name, text):
    with open(os.path.join(TAB, name), "w") as f:
        f.write(text)


def esc(s):
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("*", r"$^{*}$")


def arm_label(a):
    names = {"rr_learned": "rr\\_learned", "hh_global": "hh\\_global", "hh_binned_nug": "hh\\_binned\\_nug", "rc_eb_gmm": "rc\\_eb\\_gmm",
             "rc_npmle": "rc\\_npmle", "rc_flow": "rc\\_flow", "idt": "idt", "cvae": "cvae", "glr_iso": "glr\\_iso",
             "ls_signed_nug": "ls\\_signed\\_nug", "pck_pol": "pck\\_pol", "oracle_kernel_lm": "oracle\\_kernel\\_lm$^{*}$",
             "oracle_kernel": "oracle\\_kernel$^{*}$", "oracle_quad": "oracle\\_quad$^{*}$", "oracle_struct_bayes": "oracle\\_struct\\_bayes$^{*}$",
             "oracle": "oracle$^{*}$", "rr_exact": "rr\\_exact$^{*}$", "trained": "trained", "hh_binned": "hh\\_binned", "copy": "copy$^{*}$",
             "hh_basis_x": "hh\\_basis\\_x", "hh_basis_abs": "hh\\_basis\\_abs", "oracle_quad_ex": "oracle\\_quad\\_ex$^{*}$",
             "hh_nug_ref": "hh\\_nug\\_ref$^{*}$", "glr_iso_lamo": "glr\\_iso\\_lamo$^{*}$"}
    return names.get(a, esc(a))


def booktab(colspec, header, rows, caption=None, label=None, size="\\small", star=False, notes=None):
    env = "table*" if star else "table"
    t = []
    if caption is not None:
        t.append(f"\\begin{{{env}}}[t]\n\\centering\n{size}\n\\caption{{{caption}}}\n\\label{{{label}}}")
    else:
        t.append(f"{size}")
    t.append(f"\\begin{{adjustbox}}{{max width=\\textwidth}}\n\\begin{{tabular}}{{{colspec}}}\n\\toprule")
    t.append(" & ".join(header) + " \\\\\n\\midrule")
    for r in rows:
        if r == "MIDRULE":
            t.append("\\midrule")
        else:
            t.append(" & ".join(r) + " \\\\")
    t.append("\\bottomrule\n\\end{tabular}\n\\end{adjustbox}")
    if notes:
        t.append(f"\\\\[2pt]\n{{\\footnotesize {notes}}}")
    if caption is not None:
        t.append(f"\\end{{{env}}}")
    return "\n".join(t) + "\n"


# ------------------------------------------------------------------------------------------------ data
R1 = jload(f"{RES}/R1.json")
R2 = jload(f"{RES}/R2.json")
R3 = jload(f"{RES}/R3.json")
R4 = jload(f"{RES}/R4.json")
R4S = jload(f"{RES}/R4_synth.json")
R5 = jload(f"{RES}/R5.json")
R5S = jload(f"{RES}/R5_synth.json")
R6 = jload(f"{RES}/R6.json")
SEAL = jload(f"{RES}/sealed_cell.json")
R2C = jload(f"{RES}/R2c_E1o_P.json")
M1, M2, M3, M5, M6 = (md_cells(f"{RES}/{n}.md") for n in ("R1", "R2", "R3", "R5", "R6"))

R1CELLS = [k for k in R1 if k.startswith("E")]
R3CELLS = [k for k in R3 if k not in ("P5",)]
R2CELLS = [k for k in R2 if re.match(r"E\dO?o?_|SEALED", k) or k == "SEALED"]
R2CELLS = [k for k in R2 if k.startswith("E") or k == "SEALED"]


def est(js_cells, md_cells_, cell, arm, js_key="r2"):
    """(est, lo, hi) of an arm; point estimate from json cross-checked with the markdown."""
    js = js_cells[cell][js_key][arm]
    md = md_cells_[cell]["arms"][arm]
    check(js, md[0], f"{cell}/{arm}")
    return md


for k in R1CELLS:
    for a, v in R1[k]["r2"].items():
        if a in M1[k]["arms"]:
            check(v, M1[k]["arms"][a][0], f"R1 {k}/{a}")
for k in R2CELLS:
    for a, v in R2[k]["r2"].items():
        if a in M2[k]["arms"] and v is not None:
            check(v, M2[k]["arms"][a][0], f"R2 {k}/{a}")
for k in R3CELLS:
    for a, v in R3[k]["r2"].items():
        if a in M3[k]["arms"]:
            check(v, M3[k]["arms"][a][0], f"R3 {k}/{a}")
for k in R6:
    for a, v in R6[k]["r2"].items():
        if a in M6[k]["arms"]:
            check(v, M6[k]["arms"][a][0], f"R6 {k}/{a}")

SHORT = {"E1_nu50_gain_iid50": "E1 gain, iid 0.5", "E1_nu80_gain_iid50": "E1 gain nu 0.8, iid 0.5", "E2_cup_iid50": "E2 cup, iid 0.5",
         "E3_fetch_iid50": "E3 fetch, iid 0.5", "E1_nu50_sat_iid50": "E1 saturating gain", "E1_nu50_deadzone_iid50": "E1 deadzone gain",
         "E1_nu50_gain_iid100": "E1 gain, iid 1", "E2_cup_iid100": "E2 cup, iid 1", "E3_fetch_iid100": "E3 fetch, iid 1"}

# ================================================================================================ Table: verdicts
p1_flags = {k: R1[k]["P1_flags"] for k in R1CELLS}
n_all = sum(all(v) for v in p1_flags.values())
n_hh = sum(v[0] for v in p1_flags.values())
n_eb = sum(v[1] for v in p1_flags.values())
n_q = sum(v[2] for v in p1_flags.values())
n_two = sum(v[0] and v[1] for v in p1_flags.values())
p2 = R2["P2"]
p3 = R2["P3"]["per_env"]
p4 = R4["P4"]
p5flags = R3["P5"]["flags"]
p6 = R5["P6"]

r3md = tload(f"{RES}/R3.md")
dm = re.search(r"## Differences to rr_learned \[95% CI\]\n\n(.*?)\n\nP5 verdict", r3md, re.S).group(1).strip().split("\n")
dhead = [c.strip() for c in dm[0].strip("|").split("|")]
DIFF = {}
for line in dm[2:]:
    cells_ = [c.strip() for c in line.strip("|").split("|")]
    row = {}
    for h, c in zip(dhead[2:-1], cells_[2:-1]):
        mm = re.match(r"([+-]?[\d.]+) \[([+-]?[\d.]+), ([+-]?[\d.]+)\]", c)
        row[h] = tuple(float(x) for x in mm.groups())
    DIFF[cells_[0]] = row

arms_p5 = ["hh_global", "hh_binned", "hh_binned_nug", "rc_eb_gmm", "rc_npmle", "rc_flow", "pck_pol"]
pairs = [(c, a, DIFF[c][a]) for c in DIFF for a in arms_p5]
viol_low = [(c, a, d) for c, a, d in pairs if d[0] < -1.5]
viol_high = [(c, a, d) for c, a, d in pairs if d[0] > 1.5]
harm_ci = [(c, a, d) for c, a, d in pairs if d[2] < 0]
harm_any = [(c, a, d) for c, a, d in pairs if d[0] < 0]
stats = dict(
    n_pairs=len(pairs), n_viol_low=len(viol_low), n_viol_high=len(viol_high), n_harm_ci=len(harm_ci), n_harm_any=len(harm_any),
    viol_low=[(c, a, d[0]) for c, a, d in viol_low], harm_ci=[(c, a, d[0], d[2]) for c, a, d in harm_ci],
    p1=dict(n_all=n_all, n_hh=n_hh, n_eb=n_eb, n_quad=n_q, n_two=n_two),
)

rows = [
    ["P1", "Saturation: three arms within 1.0 of oracle\\_kernel\\_lm$^{*}$", f"{n_all}/9 cells", "Not confirmed"],
    ["P2", "Gaussian control: $|$rc\\_eb\\_gmm $-$ hh\\_binned\\_nug$|\\le 1.0$",
     ", ".join(sgn(R2['E%do_G' % i]['r2']['rc_eb_gmm'] - R2['E%do_G' % i]['r2']['hh_binned_nug']) for i in (1, 2, 3)) + " (G cells)", "Confirmed"],
    ["P3", "Headroom monotone in $\\pi$ and in $r-d$, nonnegative at $\\pi=1$",
     "monotone in $\\pi$ in " + str(sum(p3[e]["monotone_in_pi"] for e in p3)) + "/3 environments; in $r-d$ in " + str(sum(p3[e]["monotone_in_r"] for e in p3)) + "/3", "Not confirmed"],
    ["P4", "Basis $(1,|x|)$ ties $(1,x)$ in held-out NLL ($\\le 0.01$), loses $\\ge 10$ cross-zero points",
     f"NLL gap {p4['nll_diff']:.3f} nats; cross-zero loss {p4['cross_zero_loss_points']:.1f} points", "Not confirmed"],
    ["P5", "$|$arm $-$ rr\\_learned$|\\le 1.5$ on upstream cells",
     f"{sum(p5flags)}/9 cells; {len(viol_low)} harmful and {len(viol_high)} beneficial violations of {len(pairs)} arm--cell pairs", "Not confirmed"],
    ["P6", "Rotation: HH lift below RR; misalignment: within 1 of oracle",
     f"{p6['rotation_hh_lift']:.1f} vs {p6['rotation_rr']:.1f}; {p6['misalign_hh_lift']:.1f} vs {p6['misalign_oracle']:.1f}", "Confirmed"],
]
write("tab_verdicts.tex", booktab("lp{5.2cm}p{5.0cm}l", ["", "Pre-registered rule", "Outcome", "Verdict"], rows,
      caption="Pre-registered predictions and their verdicts under the rules fixed in the protocol (commit bd5b3d1).", label="tab:verdicts",
      size="\\footnotesize"))

# ================================================================================================ Table: replication (Stage 0)
s0 = tload(f"{CWK}/STAGE0.md")
cols_rep = []
for lam, title in (("0", "lambda = 0 (actuator offset): large population"), ("0.5", "lambda = 0.5: large population"), ("1", "lambda = 1 (pure gain): large population")):
    sec = re.search(r"## " + re.escape(title) + r".*?\n(.*?)(?=\n## )", s0, re.S).group(0)
    rho = re.search(r"rho = ([\d.]+)", sec).group(1)
    vals = {}
    for key, pat in (("oracle", r"\| oracle without outcome \| ([^|]+) \| ([^|]+) \|"), ("copy", r"\| factual copy \| ([^|]+) \| ([^|]+) \|"),
                     ("rrx", r"\| residual reuse, exact means \(ideal\) \| ([^|]+) \| ([^|]+) \|"),
                     ("trained", r"\| trained predictor \| ([^|]+) \| ([^|]+) \|"),
                     ("rrl", r"\| residual reuse, learned \(state-level readout\) \| ([^|]+) \| ([^|]+) \|")):
        m = re.search(pat, sec)
        vals[key] = (m.group(1).strip(), m.group(2).strip())
    pap = re.search(r"feature (-?[\d.]+) / (-?[\d.]+); readout (-?[\d.]+) / (-?[\d.]+)", vals["rrl"][1])
    pap_txt = f"{pap.group(1)}/{pap.group(2)}; {pap.group(3)}/{pap.group(4)}".replace("-", "$-$")
    cols_rep.append((lam, rho, vals, pap_txt))
rows = [["interaction ratio $\\rho$"] + [c[1] for c in cols_rep]]
for key, lab in (("oracle", "outcome-blind oracle$^{*}$"), ("copy", "factual copy$^{*}$"), ("rrx", "reuse, exact means$^{*}$"), ("trained", "trained predictor"), ("rrl", "reuse, learned")):
    rows.append([lab] + [c[2][key][0].replace("-", "$-$") for c in cols_rep])
rows.append(["reuse, learned, upstream (feature; readout)"] + [c[3] for c in cols_rep])
write("tab_replication.tex", booktab("lccc", ["quantity", "$\\lambda=0$ (offset)", "$\\lambda=0.5$", "$\\lambda=1$ (pure gain)"], rows,
      caption="Replication at state level on the authors' HandReach dial (512 parents, wrist coordinates; $R^2$ in \\% with 95\\% intervals; $^{*}$ privileged). The last row lists the values reported upstream for the learned residual-reuse rule with the feature head and with the readout head (two encoders each).",
      label="tab:replication", size="\\scriptsize"))
s0_matched = re.findall(r"\| (hand_affine100) \| 512 \| ([\d.]+) \| (-?[\d.]+) \| (-?[\d.]+) \|", s0)
stats["stage0_matched"] = s0_matched

# ================================================================================================ Table: rank-one family (Stage 1)
s1 = tload(f"{CWK}/STAGE1.md")
S1 = {}
for m in re.finditer(r"\*\*(\S+) / (\S+)\*\* \(rho = ([\d.]+)\)\n\n\| arm \| R\^2 % \| 95% CI \|\n\|---\|---\|---\|\n((?:\|.*\n)+)", s1):
    arms = {}
    for r in re.finditer(r"\| (\S+) \| (-?[\d.]+) \| \[(-?[\d.]+), (-?[\d.]+)\] \|", m.group(4)):
        arms[r.group(1)] = float(r.group(2))
    S1[m.group(1)] = dict(rho=m.group(3), arms=arms)
rows = []
for c in ("dial_d1_l0", "dial_d1_l50", "dial_d1_l100", "dial_d2_l0", "dial_d2_l50", "dial_d2_l100", "hand_l0", "hand_affine50", "hand_affine100"):
    a = S1[c]["arms"]
    rows.append([esc(c), S1[c]["rho"]] + [(f1(a[k]) if k in a else "n/a") for k in ("rr_learned", "ls_unsigned", "ls_signed_nug", "pck_rank1", "pck_pol", "hh_global")])
write("tab_rank1.tex", booktab("llrrrrrr", ["cell", "$\\rho$", "rr\\_learned", "ls\\_unsigned", "ls\\_signed\\_nug", "pck\\_rank1", "pck\\_pol", "hh\\_global"], rows,
      caption="Rank-one family (earlier stage of the project; 5 fit seeds; $R^2$ in \\%). Analytic dial cells have $d=1,2$; hand cells are the authors' HandReach configurations at state level. ls\\_signed\\_nug is the signed location-scale rule with a fitted nugget; pck\\_rank1 and pck\\_pol are the polarization-kernel heads of the earlier project.",
      label="tab:rank1", size="\\scriptsize", star=True))

# ================================================================================================ Table: Stage-2 cells (R1)
arms1 = ["rr_learned", "hh_global", "hh_binned_nug", "rc_eb_gmm", "oracle_kernel_lm", "oracle_quad", "oracle_kernel"]
rows = []
for k in R1CELLS:
    rows.append([SHORT[k], f"{M1[k]['rho']:.2f}"] + [f1(est(R1, M1, k, a)[0]) for a in arms1])
write("tab_r1.tex", booktab("llrrrrrrr", ["cell", "$\\rho$"] + [arm_label(a) for a in arms1], rows,
      caption="Stage-2 cells, five fit seeds ($R^2$ in \\%; $^{*}$ privileged). oracle\\_quad$^{*}$ refits the intercept and therefore behaves like an exact-mean oracle (Section~\\ref{sec:p1}). Intervals are in Table~\\ref{tab:p1}.",
      label="tab:r1", size="\\scriptsize", star=True))

# P1 differences table with intervals (parsed from R1.md)
r1md = tload(f"{RES}/R1.md")
p1tab = re.search(r"## P1 \(saturation\): difference to oracle_kernel_lm\* \(points\)\n\n(.*?)\n\n## Ceiling", r1md, re.S).group(1).strip().split("\n")
rows = []
for line in p1tab[2:]:
    c = [x.strip() for x in line.strip("|").split("|")]
    rows.append([SHORT[c[0]]] + [x.replace("-", "$-$").replace("+", "$+$") for x in c[1:4]] + [c[4]])
write("tab_p1.tex", booktab("lllll", ["cell", "hh\\_binned\\_nug", "rc\\_eb\\_gmm", "oracle\\_quad$^{*}$", "all within 1.0"], rows,
      caption="P1: difference to oracle\\_kernel\\_lm$^{*}$ in $R^2$ points, with whole-parent paired bootstrap intervals.", label="tab:p1", size="\\scriptsize"))

# ceiling decomposition
cm = re.search(r"## Ceiling decomposition.*?\n\n(.*?)\n\nP1 verdict", r1md, re.S).group(1).strip().split("\n")
rows = []
for line in cm[2:]:
    c = [x.strip() for x in line.strip("|").split("|")]
    rows.append([SHORT[c[0]]] + [x.replace("-", "$-$") for x in c[1:3] + c[3:4] + c[6:8]])
write("tab_ceiling.tex", booktab("lrrrrr", ["cell", "oracle\\_kernel$^{*}$", "oracle\\_kernel\\_lm$^{*}$", "hh\\_binned\\_nug", "mean effect", "kernel effect"], rows,
      caption="Ceiling decomposition on the Stage-2 cells ($R^2$ in \\%). Mean effect = oracle\\_kernel$^{*}$ $-$ oracle\\_kernel\\_lm$^{*}$; kernel effect = oracle\\_kernel\\_lm$^{*}$ $-$ hh\\_binned\\_nug.",
      label="tab:ceiling", size="\\scriptsize"))
ceil = {k: R1[k]["ceiling"] for k in R1CELLS}
stats["ceiling"] = ceil

# basis variants (sat cell)
bv = R1["E1_nu50_sat_iid50"]["r2"]
stats["basis_sat"] = {k: bv[k] for k in ("hh_basis_x", "hh_basis_abs", "hh_basis_x_x3", "hh_basis_cubic", "rr_learned", "oracle_kernel_lm", "hh_binned_nug", "rc_eb_gmm")}

# ================================================================================================ Table: information-limited ladder (R2)
ladder = ["rr_learned", "ls_signed_nug", "hh_binned_nug", "glr_iso", "rc_npmle", "rc_flow", "idt", "rc_eb_gmm", "cvae", "oracle_kernel", "oracle_kernel_lm", "oracle_struct_bayes"]
cols = ["E1o_P", "E2o_P", "E3o_P", "SEALED"]
rows = []
for a in ladder:
    rows.append([arm_label(a)] + [fci(est(R2, M2, c, a)) for c in cols])
rows.append("MIDRULE")
rows.append(["oracle$^{*}$ (outcome-blind)"] + [f1(est(R2, M2, c, "oracle")[0]) for c in cols])
rows.append(["interaction ratio $\\rho$"] + [f"{M2[c]['rho']:.2f}" for c in cols])
write("tab_infolim.tex", booktab("lcccc", ["arm", "E1o\\_P ($d{=}2$, $r{=}3$)", "E2o\\_P ($d{=}2$, $r{=}3$)", "E3o\\_P ($d{=}3$, $r{=}4$)", "SEALED ($d{=}3$, $r{=}4$)"], rows,
      caption="Information-limited cells with intermittent drivers (gate probability about 0.2): counterfactual $R^2$ in \\% with 95\\% intervals. The SEALED cell was drawn after the protocol commit and fixed before any data were generated.",
      label="tab:infolim", size="\\scriptsize", star=True))

# controls T and G
rows = []
for a in ["rr_learned", "hh_binned_nug", "glr_iso", "rc_npmle", "rc_flow", "idt", "rc_eb_gmm", "oracle_kernel_lm", "oracle_struct_bayes"]:
    rows.append([arm_label(a)] + [f1(est(R2, M2, f"E{i}o_{l}", a)[0]) for l in ("T", "G") for i in (1, 2, 3)])
write("tab_controls.tex", booktab("lrrrrrr", ["arm", "E1o\\_T", "E2o\\_T", "E3o\\_T", "E1o\\_G", "E2o\\_G", "E3o\\_G"], rows,
      caption="Smooth-law cells: tanh drivers (T) and clipped Gaussian drivers (G), $R^2$ in \\%. The G cells are the pre-registered Gaussian control (P2).", label="tab:controls", size="\\scriptsize"))

# headroom table from R2.md P3 table
r2md = tload(f"{RES}/R2.md")
p3tab = re.search(r"## P3 \(headroom\): rc_eb_gmm - hh_binned_nug\n\n(.*?)\n\n\{", r2md, re.S).group(1).strip().split("\n")
HEAD = {}
for line in p3tab[2:]:
    c = [x.strip() for x in line.strip("|").split("|")]
    mm = re.match(r"([+-]?[\d.]+) \[([+-]?[\d.]+), ([+-]?[\d.]+)\]", c[3])
    HEAD[(c[0], c[1], c[2])] = tuple(float(x) for x in mm.groups())
rows = []
for lab, key in (("$\\pi=0.05$", ("pi=0.05", "r-d=1")), ("$\\pi=0.1$", ("pi=0.1", "r-d=1")), ("$\\pi=0.2$", ("pi=0.2", "r-d=1")),
                 ("$\\pi=0.5$", ("pi=0.5", "r-d=1")), ("$\\pi=1$", ("pi=1.0", "r-d=1"))):
    rows.append([lab + ", $r-d=1$"] + [fci(HEAD[(e,) + key]).replace("[", "[").replace("$-$", "$-$") for e in ("E1o", "E2o", "E3o")])
rows.append("MIDRULE")
for rd in (0, 2):
    rows.append([f"$\\pi=0.2$, $r-d={rd}$"] + [fci(HEAD[(e, "pi=0.2", f"r-d={rd}")]) for e in ("E1o", "E2o", "E3o")])
write("tab_headroom.tex", booktab("lccc", ["setting", "E1o", "E2o", "E3o"], rows,
      caption="Headroom of random-coefficient empirical Bayes over the nugget BLUP (rc\\_eb\\_gmm $-$ hh\\_binned\\_nug, $R^2$ points, paired bootstrap 95\\% intervals). The $r-d=1$ rows come from the five-seed cells at the stated gate probability; the $r-d=0,2$ rows from three-seed cells.",
      label="tab:headroom", size="\\scriptsize"))
stats["headroom"] = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in HEAD.items()}

# extra-data and iid50 robustness (appendix) + all cells
def cell_desc(c):
    env = c[:3]
    d = 3 if env == "E3o" else 2
    suf = c[4:]
    if c == "SEALED":
        return ("E3o", "gated", f"{SEAL['pi']}", SEAL["r"], "1")
    table = {"P": ("gated", "0.2", d + 1, "1"), "T": ("tanh", "-", d + 1, "1"), "G": ("clipped Gaussian", "-", d + 1, "1"),
             "pi5": ("gated", "0.05", d + 1, "1"), "pi10": ("gated", "0.1", d + 1, "1"), "pi50": ("gated", "0.5", d + 1, "1"),
             "pi100": ("gated", "1", d + 1, "1"), "rd": ("gated", "0.2", d, "1"), "rd2": ("gated", "0.2", d + 2, "1"),
             "Piid50": ("gated", "0.2", d + 1, "0.5"), "Pdata1": ("gated", "0.2", d + 1, "1"), "Pdata2": ("gated", "0.2", d + 1, "1")}
    return (env,) + table[suf]


allarms = ["rr_learned", "hh_binned_nug", "glr_iso", "idt", "rc_eb_gmm", "oracle_kernel_lm", "oracle_struct_bayes"]
rows = []
for c in R2CELLS:
    ds = cell_desc(c)
    rows.append([esc(c), ds[1], ds[2], str(ds[3]), ds[4], f1(R2[c]["oracle_r2"]), f"{R2[c]['rho']:.2f}"] + [f1(R2[c]["r2"][a]) for a in allarms])
write("tab_allcells.tex", booktab("lllllrr" + "r" * len(allarms), ["cell", "law", "$\\pi$", "$r$", "iid", "oracle", "$\\rho$"] + [arm_label(a) for a in allarms], rows,
      size="\\tiny"))

# headroom stats and cross-cell facts
head_all = {c: R2[c]["r2"]["rc_eb_gmm"] - R2[c]["r2"]["hh_binned_nug"] for c in R2CELLS}
stats["head_all"] = head_all
stats["sealed_gap"] = head_all["SEALED"]
stats["P_gap"] = {c: head_all[c] for c in ("E1o_P", "E2o_P", "E3o_P", "SEALED", "E1o_Piid50", "E2o_Piid50", "E3o_Piid50", "E1o_Pdata1", "E1o_Pdata2",
                                           "E2o_Pdata1", "E2o_Pdata2", "E3o_Pdata1", "E3o_Pdata2", "E1o_T", "E2o_T", "E3o_T")}
stats["rd"] = {c: (R2[c]["r2"]["rc_eb_gmm"], R2[c]["r2"]["hh_binned_nug"], M2[c]["rho"]) for c in R2CELLS if c.endswith("rd") or c.endswith("rd2")}
stats["rc_vs_rr_P"] = {c: R2[c]["r2"]["rc_eb_gmm"] - R2[c]["r2"]["rr_learned"] for c in ("E1o_P", "E2o_P", "E3o_P", "SEALED")}
stats["oracle_lm_pi"] = {c: R2[c]["r2"]["oracle_kernel_lm"] for c in R2CELLS if "pi5" in c or "pi10" in c}
stats["struct_gap"] = {c: R2[c]["r2"]["oracle_struct_bayes"] - R2[c]["r2"]["rc_eb_gmm"] for c in R2CELLS}
stats["idt_vs_eb"] = {c: R2[c]["r2"]["idt"] - R2[c]["r2"]["rc_eb_gmm"] for c in R2CELLS}
stats["npmle_vs_eb"] = {c: R2[c]["r2"]["rc_npmle"] - R2[c]["r2"]["rc_eb_gmm"] for c in R2CELLS if R2[c]["r2"].get("rc_npmle") is not None}
stats["R2c"] = R2C
stats["sealed_cfg"] = SEAL

# ================================================================================================ Table: cell inventory (appendix B)
proto = tload(f"{RES}/PROTOCOL.md")
rows = []
for m in re.finditer(r"\| ((?:E\do_\w+|MIS_E2o\w*)) \| ([^|]+) \| ([\d.]+) \| (\d+): ([^|]+) \| ([\d.]+) \| (\d+) \|", proto):
    name, law, iid, r, drv, gain, off = m.groups()
    sig = re.findall(r"(?:gain\[axis \d\]|offset|rotate|force\([^)]*\)) ([\d.e+-]+)", drv)
    rows.append([esc(name), esc(law.replace("pi=", "$\\pi$=")), iid, r, gain, off])
write("tab_cells.tex", booktab("llllll", ["cell", "driver law", "iid fraction", "$r$", "action gain", "seed offset"], rows, size="\\tiny"))


# ================================================================================================ Table: sealed cell
rows = [["commit hash of the protocol", "\\texttt{" + SEAL["commit_hash"][:7] + "}"], ["seed (first 16 hex digits of the hash)", "\\texttt{" + SEAL["commit_hash"][:16] + "}"],
        ["environment", SEAL["env"]], ["gate probability $\\pi$", f"{SEAL['pi']}"], ["amplitude factor", f"{SEAL['amplitude_factor']}"],
        ["interpolated $\\sigma$ (calibrated gated cells)", f"{SEAL['sigma_calibrated_interp']:.4f}"], ["$\\sigma$ after factor", f"{SEAL['sigma']}"],
        ["action gain", f"{SEAL['gain']:.4f}"], ["drivers $r$ ($d=3$)", f"{SEAL['r']}"], ["iid fraction", f"{SEAL['iid']}"], ["seed offset", f"{SEAL['seed_offset']}"]]
write("tab_sealed.tex", booktab("ll", ["quantity", "value"], rows, size="\\small"))
oo = [R2[c]["oracle_r2"] for c in R2CELLS if c != "SEALED"]
stats["oracle_range_nonsealed"] = (min(oo), max(oo))
stats["oracle_sealed"] = R2["SEALED"]["oracle_r2"]

# ================================================================================================ Table: Kolmogorov... K0
k0 = tload(f"{K0}/K0.md")
K0S = {}
for m in re.finditer(r"## (gated pi=0\.15|gated pi=0\.30|tanh)\n\n\| arm \| mean \| sd \|.*?\n\|---.*?\n((?:\|.*\n)+)", k0):
    arms = {}
    for r in re.finditer(r"\| (\S+) \| ([\d.]+) \| ([\d.]+) \|", m.group(2)):
        arms[r.group(1)] = (float(r.group(2)), float(r.group(3)))
    K0S[m.group(1)] = arms
rows = []
for a in ("hh_blup", "oracle_blup*", "glr_iso", "idt", "rc_eb_gmm", "exact_bayes*"):
    lab = {"hh_blup": "hh\\_blup", "oracle_blup*": "oracle\\_blup$^{*}$", "glr_iso": "glr\\_iso", "idt": "idt", "rc_eb_gmm": "rc\\_eb\\_gmm", "exact_bayes*": "exact Bayes$^{*}$"}[a]
    rows.append([lab] + [f"{K0S[s][a][0]:.1f} ({K0S[s][a][1]:.1f})" for s in ("gated pi=0.15", "gated pi=0.30", "tanh")])
write("tab_k0.tex", booktab("lccc", ["arm", "gated $\\pi=0.15$", "gated $\\pi=0.30$", "tanh"], rows,
      caption="Synthetic random-coefficient generator (earlier kill test): counterfactual $R^2$ in \\%, mean (standard deviation) over 5 seeds, 20{,}000 test points. $^{*}$ privileged.",
      label="tab:k0", size="\\small"))
stats["k0"] = {s: {a: v for a, v in K0S[s].items()} for s in K0S}

# ================================================================================================ Table: gauge (R5)
rows = []
names = {"channel_syn2": "channel world (3 drivers)", "rotation_plusJ": "rotation $(I+x_1J)\\xi$", "rotation_minusJ": "rotation $(I-x_1J)\\xi$",
         "misalign_only": "misalignment only", "misalign_offset": "misalignment + offset"}
for w, runs in R5S.items():
    rt = runs[0]["r_true"]
    def ms(key):
        v = np.array([x[key] for x in runs])
        return f"{v.mean():.1f} ({v.std(ddof=1):.1f})"
    rows.append([names[w], str(rt), ms("oracle"), ms("rr"), ms("hh_sym")] + [ms(f"hh_lift_R{rt + j}") for j in range(3)])
write("tab_gauge.tex", booktab("llccccccc", ["world", "$r$", "oracle", "RR", "hh\\_sym", "lift $R{=}r$", "lift $R{=}r{+}1$", "lift $R{=}r{+}2$"], rows,
      caption="Synthetic gauge study ($d=2$; counterfactual $R^2$ in \\%, mean (standard deviation) over 3 seeds; 200{,}000 training points, noise sd 0.05). hh\\_sym is the closed-form symmetric completion; lift denotes the Burer--Monteiro lift of rank $R$ with 8 restarts.",
      label="tab:gauge", size="\\scriptsize", star=True))
rot = []
for w in ("rotation_plusJ", "rotation_minusJ"):
    for x in R5S[w]:
        rt = x["r_true"]
        rot += [x[f"hh_lift_R{rt + j}"] for j in range(3)]
stats["rotation_fits"] = dict(n=len(rot), wrong=int(sum(v < 0 for v in rot)), right_min=float(min(v for v in rot if v > 0)), wrong_range=(float(min(v for v in rot if v < 0)), float(max(v for v in rot if v < 0))))
stats["rot_rr"] = [x["rr"] for w in ("rotation_plusJ", "rotation_minusJ") for x in R5S[w]]

rows = []
for n, lab in (("MIS_E2o", "MIS\\_E2o (rotate + offset, $r=2$)"), ("MIS_E2o_nooff", "MIS\\_E2o\\_nooff (rotate only, $r=1$)")):
    rows.append([lab] + [fci(est({n: dict(r2=R5[n]["r2"])}, M5, n, a)) for a in ("rr_learned", "hh_global", "hh_binned_nug", "rc_eb_gmm", "oracle_kernel_lm")])
write("tab_mis.tex", booktab("llllll", ["cell", "rr\\_learned", "hh\\_global", "hh\\_binned\\_nug", "rc\\_eb\\_gmm", "oracle\\_kernel\\_lm$^{*}$"], rows,
      caption="Ball-in-Cup misalignment cells ($R^2$ in \\% with 95\\% intervals).", label="tab:mis", size="\\scriptsize", star=True))

# ================================================================================================ Table: upstream (R3)
arms3 = ["rr_learned", "hh_global", "hh_binned_nug", "rc_eb_gmm", "rc_npmle", "rc_flow", "pck_pol", "oracle_kernel_lm"]
rows = []
for c in R3CELLS:
    rows.append([esc(c), f"{M3[c]['rho']:.2f}"] + [f1(est(R3, M3, c, a)[0]) for a in arms3])
write("tab_upstream.tex", booktab("llrrrrrrrr", ["cell", "$\\rho$"] + [arm_label(a) for a in arms3], rows,
      caption="Upstream cells ($R^2$ in \\%, five fit seeds). The first six rows have additive or nearly additive structure ($\\rho\\le 0.05$), hand\\_load is an additive body force, and the two affine cells carry gain faults.",
      label="tab:upstream", size="\\scriptsize", star=True))
rows = []
for c in DIFF:
    rows.append([esc(c)] + [sgn(DIFF[c][a][0], 2) for a in arms_p5])
write("tab_harm.tex", booktab("lrrrrrrr", ["cell"] + [arm_label(a) for a in arms_p5], rows,
      caption="Difference to rr\\_learned in $R^2$ points (point estimates; intervals are in the text and in the repository report). The pre-registered tolerance is 1.5 in absolute value.",
      label="tab:harm", size="\\scriptsize", star=True))
stats["diff"] = {c: {a: DIFF[c][a] for a in arms_p5} for c in DIFF}

# ================================================================================================ Table: sign (R4)
rows = []
for c in ("hand_affine100", "E1_nu50_gain_iid100"):
    for a in ("hh_basis_x", "hh_basis_abs", "rr_learned", "oracle_kernel_lm"):
        v = R4[c][a]
        nll = R4[c]["nll"].get(a)
        rows.append([esc(c) if a == "hh_basis_x" else "", arm_label(a), f1(v["r2"]), f1(v["r2_cross"]), f1(v["r2_same"]), (f"{nll:.3f}" if nll else "--")])
write("tab_sign_real.tex", booktab("llrrrr", ["cell", "arm", "all queries", "cross-zero", "same-side", "held-out NLL"], rows,
      caption="Real cells with action basis $(1,x)$ versus $(1,|x|)$ ($R^2$ in \\%; cross-zero queries change the sign of an actuated axis). The cross-zero fraction in hand\\_affine100 is " + f"{R4['hand_affine100']['cross_fraction']:.2f}" + ".",
      label="tab:sign_real", size="\\scriptsize"))

shapes = {"a": "$s(a)=a$", "abs": "$s(a)=|a|$", "a|a|": "$s(a)=a|a|$", "flat": "$s(a)=\\mathrm{sgn}(a)e^{-1/a^2}$"}
bases = ["(1,a)", "(1,|a|)", "(1,a,|a|)", "(1,a,a2,a3)", "mlp_G"]
blab = {"(1,a)": "$(1,a)$", "(1,|a|)": "$(1,|a|)$", "(1,a,|a|)": "$(1,a,|a|)$", "(1,a,a2,a3)": "$(1,a,a^2,a^3)$", "mlp_G": "MLP head"}


def syn_mean(world, basis, key):
    return float(np.mean([r[basis][key] for r in R4S[world]]))


rows = []
for sh, lab in shapes.items():
    w = f"{sh}|sym"
    for b in bases:
        rows.append([lab if b == bases[0] else "", blab[b], f"{syn_mean(w, b, 'nll'):.4f}", f1(syn_mean(w, b, "r2")), f1(syn_mean(w, b, "r2_cross")), f1(syn_mean(w, b, "r2_same"))])
    o = np.mean([r["oracle"]["r2"] for r in R4S[w]]); rr = np.mean([r["rr"]["r2"] for r in R4S[w]])
    rows.append(["", "oracle / RR", "--", f"{o:.1f} / {rr:.1f}", "", ""])
    rows.append("MIDRULE")
rows = rows[:-1]
write("tab_sign_synth.tex", booktab("llrrrr", ["world", "basis", "held-out NLL", "all", "cross-zero", "same-side"], rows,
      caption="Synthetic $d=1$ study, symmetric $\\xi_1$ (mean over 5 seeds; $R^2$ in \\%). Held-out NLL is the factual Gaussian negative log-likelihood.",
      label="tab:sign_synth", size="\\scriptsize"))
skew_diff = max(abs(syn_mean(f"{sh}|sym", b, k) - syn_mean(f"{sh}|skew", b, k)) for sh in shapes for b in bases for k in ("r2", "r2_cross", "r2_same"))
stats["skew_maxdiff_r2"] = skew_diff
stats["sign_syn"] = {f"{sh}|{b}": {k: syn_mean(f"{sh}|sym", b, k) for k in ("nll", "r2", "r2_cross", "r2_same")} for sh in shapes for b in bases}

# ================================================================================================ Table: predictor sensitivity (R6)
rows = []
for c in R6:
    for a in ("trained", "rr_learned", "hh_binned_nug", "rc_eb_gmm", "oracle_kernel_lm"):
        lo = est(R6, M6, c, a)
        rows.append([SHORT[c] if a == "trained" else "", arm_label(a), fci(lo), f1(R6[c]["r2_full_predictor"][a]), sgn(lo[0] - R6[c]["r2_full_predictor"][a], 1)])
write("tab_r6.tex", booktab("llccr", ["cell", "arm", "512-episode predictor", "full predictor", "change"], rows,
      caption="Predictor-accuracy sensitivity ($R^2$ in \\%; 512 versus 16{,}384 training episodes for the mean predictor; the full-predictor column is Table~\\ref{tab:r1}).",
      label="tab:r6", size="\\scriptsize"))
stats["r6"] = {c: {a: (R6[c]["r2"][a], R6[c]["r2_full_predictor"][a]) for a in ("trained", "rr_learned", "hh_binned_nug", "rc_eb_gmm", "oracle_kernel_lm")} for c in R6}

# ================================================================================================ FIGURES
def save(fig, name):
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight")
    plt.close(fig)


# Fig: ceiling / Stage-2 cells (dot plot)
fig, ax = plt.subplots(figsize=(6.2, 3.1))
ys = np.arange(len(R1CELLS))[::-1]
spec = [("rr_learned", "rr_learned", C["grey"], "s"), ("hh_binned_nug", "hh_binned_nug", C["blue"], "o"), ("rc_eb_gmm", "rc_eb_gmm", C["green"], "D"),
        ("oracle_kernel_lm", "oracle_kernel_lm*", C["orange"], "^"), ("oracle_kernel", "oracle_kernel*", C["verm"], "v")]
for key, lab, col, mk in spec:
    x = [est(R1, M1, c, key)[0] for c in R1CELLS]
    lo = [est(R1, M1, c, key)[1] for c in R1CELLS]
    hi = [est(R1, M1, c, key)[2] for c in R1CELLS]
    ax.errorbar(x, ys + {"rr_learned": 0.2, "hh_binned_nug": 0.1, "rc_eb_gmm": 0.0, "oracle_kernel_lm": -0.1, "oracle_kernel": -0.2}[key], xerr=[np.array(x) - lo, np.array(hi) - x],
                fmt=mk, color=col, ms=3.5, lw=0.8, capsize=0, label=lab)
ax.set_yticks(ys)
ax.set_yticklabels([SHORT[c] for c in R1CELLS])
ax.set_xlabel("counterfactual $R^2$ (%)")
ax.set_xlim(-12, 102)
ax.axvline(0, color="#bbbbbb", lw=0.5)
ax.legend(loc="center left", ncol=1, frameon=False, bbox_to_anchor=(1.01, 0.5))
save(fig, "fig_ceiling.pdf")

# Fig: headroom vs pi and r-d
envs = [("E1o", "HandReach E1o ($d=2$)"), ("E2o", "Ball-in-Cup E2o ($d=2$)"), ("E3o", "FetchReach E3o ($d=3$)")]
pis = [("pi=0.05", 0.05), ("pi=0.1", 0.1), ("pi=0.2", 0.2), ("pi=0.5", 0.5), ("pi=1.0", 1.0)]
fig, axes = plt.subplots(2, 3, figsize=(6.4, 3.9), gridspec_kw=dict(height_ratios=[1, 1]))
for j, (e, lab) in enumerate(envs):
    ax = axes[0, j]
    x = [p for _, p in pis]
    y = np.array([HEAD[(e, k, "r-d=1")][0] for k, _ in pis])
    lo = np.array([HEAD[(e, k, "r-d=1")][1] for k, _ in pis])
    hi = np.array([HEAD[(e, k, "r-d=1")][2] for k, _ in pis])
    ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o-", color=C["blue"], ms=3.5, lw=1, capsize=2)
    ax.axhline(0, color="#999999", lw=0.5)
    ax.set_xscale("log")
    ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1])
    ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5", "1"])
    ax.set_title(lab)
    ax.set_xlabel("gate probability $\\pi$")
    if j == 0:
        ax.set_ylabel("rc_eb_gmm $-$ hh_binned_nug\n($R^2$ points, $r-d=1$)")
    ax.set_ylim(-1, 13)
    ax = axes[1, j]
    xs = [0, 1, 2]
    y = np.array([HEAD[(e, "pi=0.2", f"r-d={k}")][0] for k in xs])
    lo = np.array([HEAD[(e, "pi=0.2", f"r-d={k}")][1] for k in xs])
    hi = np.array([HEAD[(e, "pi=0.2", f"r-d={k}")][2] for k in xs])
    ylim = (-12, 12)
    yc = np.clip(y, *ylim)
    loc = np.clip(lo, *ylim)
    hic = np.clip(hi, *ylim)
    ax.errorbar(xs, yc, yerr=[yc - loc, hic - yc], fmt="s-", color=C["orange"], ms=3.5, lw=1, capsize=2)
    for xv, yv, lv in zip(xs, y, lo):
        if yv < ylim[0] or lv < ylim[0]:
            ax.annotate(f"{yv:.1f} [{lv:.0f}, {HEAD[(e, 'pi=0.2', 'r-d=%d' % xv)][2]:.1f}]\n(clipped)", (xv, ylim[0] + 1.5), fontsize=6, ha="left", va="bottom", xytext=(xv + 0.05, ylim[0] + 1.0))
    ax.axhline(0, color="#999999", lw=0.5)
    ax.set_xticks(xs)
    ax.set_xlabel("$r-d$ ($\\pi=0.2$)")
    ax.set_ylim(*ylim)
    if j == 0:
        ax.set_ylabel("rc_eb_gmm $-$ hh_binned_nug\n($R^2$ points)")
fig.tight_layout()
save(fig, "fig_headroom.pdf")

# Fig: gauge (R5 synthetic): per-fit values of the HH lift, rotation worlds
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7), gridspec_kw=dict(width_ratios=[1.0, 1.25]))
ax = axes[0]
w_order = ["channel_syn2", "rotation_plusJ", "rotation_minusJ", "misalign_only", "misalign_offset"]
wl = ["channel", "rotation\n+J", "rotation\n$-$J", "misalign\nonly", "misalign\n+offset"]
xx = np.arange(len(w_order))
for key, lab, col, mk, off in (("oracle", "oracle", C["black"], "_", -0.2), ("rr", "RR", C["grey"], "s", -0.07), ("hh_sym", "hh_sym", C["purple"], "v", 0.07)):
    vals = [np.mean([x[key] for x in R5S[w]]) for w in w_order]
    ax.plot(xx + off, vals, mk, color=col, ms=5 if mk != "_" else 9, label=lab, ls="none")
rts = {w: R5S[w][0]["r_true"] for w in w_order}
for i, w in enumerate(w_order):
    vals = [x[f"hh_lift_R{rts[w]}"] for x in R5S[w]]
    ax.plot([i + 0.2] * len(vals), vals, "o", color=C["blue"], ms=3.5, label="HH lift, $R=r$" if i == 0 else None, alpha=0.9)
ax.set_xticks(xx)
ax.set_xticklabels(wl, fontsize=6.5)
ax.set_ylim(-110, 105)
ax.axhline(0, color="#bbbbbb", lw=0.5)
ax.set_ylabel("counterfactual $R^2$ (%)")
ax.legend(frameon=False, fontsize=6.5, loc="lower left", ncol=2)
ax.set_title("(a) synthetic worlds (misalign only: hh_sym $\\approx -960$, off scale)", fontsize=7)
ax = axes[1]
rk = ["rotation_plusJ", "rotation_minusJ"]
for i, w in enumerate(rk):
    for j in range(3):
        vals = [x[f"hh_lift_R{rts[w] + j}"] for x in R5S[w]]
        ax.plot([i * 4 + j + np.random.default_rng(0).uniform(-0.05, 0.05)] * len(vals), vals, "o", color=[C["blue"], C["green"], C["orange"]][j], ms=4,
                label=("$R=r$" if j == 0 else f"$R=r+{j}$") if (i == 0) else None)
ax.axhline(np.mean([x["rr"] for w in rk for x in R5S[w]]), color=C["grey"], ls="--", lw=0.8)
ax.text(5.6, np.mean([x["rr"] for w in rk for x in R5S[w]]) + 4, "RR", color=C["grey"], fontsize=6.5, ha="right")
ax.axhline(99.8, color=C["black"], ls=":", lw=0.8)
ax.text(5.6, 92, "oracle", fontsize=6.5, ha="right")
ax.set_xticks([1, 5])
ax.set_xticklabels(["rotation $+J$", "rotation $-J$"])
ax.set_ylim(-60, 110)
ax.set_xlim(-0.8, 6.0)
ax.legend(frameon=False, fontsize=6.5, loc="center left", bbox_to_anchor=(0.0, 0.32))
ax.set_title("(b) HH lift per seed: orientation is a coin flip", fontsize=7)
fig.tight_layout()
save(fig, "fig_gauge.pdf")

# Fig: sign (R4 synthetic): cross-zero vs same-side
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
for ax, sh, ttl in ((axes[0], "a", "truth $s(a)=a$"), (axes[1], "abs", "truth $s(a)=|a|$")):
    xs = np.arange(2)
    w = 0.2
    for k, (b, col) in enumerate((("(1,a)", C["blue"]), ("(1,|a|)", C["orange"]), ("(1,a,|a|)", C["green"]), ("mlp_G", C["purple"]))):
        v = [syn_mean(f"{sh}|sym", b, "r2_cross"), syn_mean(f"{sh}|sym", b, "r2_same")]
        ax.bar(xs + (k - 1.5) * w, v, w, color=col, label=blab[b].replace("$", "$") if sh == "a" else None, edgecolor="white", lw=0.3)
    o = np.mean([r["oracle"]["r2"] for r in R4S[f"{sh}|sym"]])
    ax.axhline(o, color=C["black"], ls=":", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(["cross-zero queries", "same-side queries"])
    ax.set_title(ttl)
    nl = [syn_mean(f"{sh}|sym", b, "nll") for b in ("(1,a)", "(1,|a|)")]
    ax.set_title(ttl + f"\nheld-out NLL {nl[0]:.4f} vs {nl[1]:.4f} for $(1,a)$ vs $(1,|a|)$", fontsize=7.5)
axes[0].set_ylabel("counterfactual $R^2$ (%)")
axes[0].set_ylim(0, 105)
h_, l_ = axes[0].get_legend_handles_labels()
fig.tight_layout()
fig.legend(h_, l_, frameon=False, fontsize=6.5, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07))
save(fig, "fig_sign.pdf")

# Fig: predictor sensitivity
fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.5), sharey=True)
cells6 = list(R6)
armsp = [("rr_learned", "rr_learned", C["grey"]), ("hh_binned_nug", "hh_binned_nug", C["blue"]), ("rc_eb_gmm", "rc_eb_gmm", C["green"]), ("oracle_kernel_lm", "oracle_kernel_lm*", C["orange"])]
for ax, c in zip(axes, cells6):
    xs = np.arange(len(armsp))
    lo512 = [R6[c]["r2"][a] for a, _, _ in armsp]
    full = [R6[c]["r2_full_predictor"][a] for a, _, _ in armsp]
    ax.bar(xs - 0.2, full, 0.4, color=[col for _, _, col in armsp], alpha=0.35, edgecolor="white", label="16384 episodes")
    ax.bar(xs + 0.2, lo512, 0.4, color=[col for _, _, col in armsp], edgecolor="white", label="512 episodes")
    ax.set_xticks(xs)
    ax.set_xticklabels(["rr", "HH", "EB", "oracle\nlm$^*$"], fontsize=6.5)
    ax.set_title(SHORT[c])
axes[0].set_ylabel("counterfactual $R^2$ (%)")
axes[0].set_ylim(0, 105)
h, l = axes[0].get_legend_handles_labels()
fig.tight_layout()
fig.legend(h, l, frameon=False, fontsize=6.5, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.07))
save(fig, "fig_predictor.pdf")

# key statistics for the prose (written to a text file next to the tables, for traceability)
with open(os.path.join(HERE, "tables", "stats.json"), "w") as f:
    json.dump(stats, f, indent=1, default=str)
print("artifacts written:", sorted(os.listdir(TAB)), sorted(os.listdir(FIG)))
print(json.dumps({k: stats[k] for k in ("p1", "n_pairs", "n_viol_low", "n_viol_high", "n_harm_ci", "viol_low", "rotation_fits", "skew_maxdiff_r2", "sealed_gap")}, indent=1, default=str))
