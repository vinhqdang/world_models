"""LaTeX tables generated from results/paper/PI.json, PI3.json, PI.md and PI3.md.

Run:  python3 paper_ml/make_tables.py     (writes paper_ml/tables/*.tex)
"""
import json
import os
import re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "paper")
OUT = os.path.join(HERE, "tables")
os.makedirs(OUT, exist_ok=True)
PI = json.load(open(os.path.join(RES, "PI.json")))
PI3 = json.load(open(os.path.join(RES, "PI3.json")))
PI_MD = open(os.path.join(RES, "PI.md")).read()
PI3_MD = open(os.path.join(RES, "PI3.md")).read()

GR = {"GROT_E2o": "Cup-GR", "GROT_E2o_off": "Cup-GRO", "GROT_E2o_weak": "Cup-GRO-w", "GROT_E1o": "Hand-GR"}
GRF = {k + "_rep": v + " (fresh)" for k, v in GR.items()}
EARLY = {"E1o_P": "Hand, 3 intermittent drivers", "E2o_P": "Cup, 3 intermittent drivers",
         "E3o_P": "Fetch, 4 intermittent drivers", "E1o_rd2": "Hand, 4 intermittent drivers",
         "E2o_rd2": "Cup, 4 intermittent drivers", "E3o_rd2": "Fetch, 5 intermittent drivers",
         "MIS_E2o": "Cup, rotation+offset", "MIS_E2o_nooff": "Cup, rotation only",
         "hand_affine100": "Hand, affine gain (upstream)", "E1_nu80_gain_iid50": "Hand, gain amplitude 0.8",
         "cup": "Cup, additive (upstream)"}
ALLCELL = {**GR, **GRF, **EARLY}


def esc(s):
    s = str(s)
    for a, b in [("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#")]:
        s = s.replace(a, b)
    return s


def write(name, body):
    open(os.path.join(OUT, name), "w").write(body)


def tab(colspec, header, rows, small=True, resize=False, pre=None, fit=False):
    s = ""
    if fit:
        s += "\\scriptsize\\setlength{\\tabcolsep}{2pt}\n"
    elif resize:
        s += "\\footnotesize\\setlength{\\tabcolsep}{3pt}\n"
    elif small:
        s += "\\small\n"
    s += "\\begin{tabular}{%s}\n\\toprule\n" % colspec
    if pre:
        s += pre + "\n"
    s += "%s \\\\\n\\midrule\n" % " & ".join(header)
    for r in rows:
        if r == "MID":
            s += "\\midrule\n"
        else:
            s += " & ".join(r) + " \\\\\n"
    s += "\\bottomrule\n\\end{tabular}"
    return s + "\n"


def ms(v, nd=1):
    return "%.*f (%.*f)" % (nd, np.mean(v), nd, np.std(v, ddof=1))


# ---------------------------------------------------------------- fresh-data cells (main Table)
V6 = PI3["V"]["V6"]["cells"]
rows = []
for k, lab in GRF.items():
    c = V6[k]
    p = c["hh_single_pooled"]
    rows.append([lab.replace(" (fresh)", ""), "%.1f" % np.mean(c["pi_lsym"]), "%.1f" % np.mean(c["pi_centre"]), "%.1f" % np.mean(c["pi_minimax"]),
                 "%.1f" % np.mean(c["hh_binned_nug"]),
                 "%.1f [%.1f, %.1f]" % (p["mean"], p["min"], p["max"]),
                 "%.1f" % np.mean(c["oracle_kernel_lm"]),
                 "%.2f / %.2f / %.1f" % (np.std(c["pi_lsym"], ddof=1), c["seed_sd"]["pi_centre"], c["seed_sd"]["hh_binned_nug"])])
write("tab_fresh.tex", tab("lrrrrrrr", ["Cell", "Sym.", "Regret", "Minimax", "HH", "Restarts", "Oracle", "sd Sym./Reg./HH"], rows, resize=True, fit=True))

rows = []
for k, lab in GRF.items():
    cr = V6[k]["criteria"]
    rows.append([lab, "%+.2f" % cr["a"]["value"], "%+.2f" % cr["b"]["value"], "%.2f" % cr["c"]["value"],
                 "%.1f" % cr["d"]["value"], "%d" % (20 if "off" not in k and "weak" not in k else 5),
                 "pass" if cr["all"] else "fail"])
write("tab_v6.tex", tab("lrrrrrl", ["Cell", "(a) vs mean restart", "(b) vs HH", "(c) seed sd", "(d) vs worst restart", "(d) threshold", "Passes"], rows))


# fresh-data full arms table
FARMS = [("rr_learned", "Reuse"), ("hh_global", "Global HH"), ("hh_binned_nug", "HH"), ("pi_minimax", "Minimax rule"),
         ("pi_centre", "Regret rule"), ("pi_lsym", "Symmetric rule"), ("oracle_kernel_lm", "Kernel oracle")]
rows = []
for k, lab in GRF.items():
    c = V6[k]
    rows.append([lab] + [ms(c[a]) for a, _ in FARMS])
write("tab_fresh_full.tex", tab("l" + "r" * len(FARMS), ["Cell"] + [b for _, b in FARMS], rows, resize=True))

# ---------------------------------------------------------------- first-round cells
ARMS = [("trained", "Blind rule"), ("rr_learned", "Reuse"), ("hh_global", "Global HH"), ("hh_binned_nug", "HH"),
        ("pi_minimax", "Minimax rule"), ("pi_centre", "Regret rule"), ("pi_lsym", "Symmetric rule"),
        ("pi_minimax_N", "Minimax, unknown noise"), ("oracle_kernel_lm", "Kernel oracle")]
rows = []
for k, lab in GR.items():
    c = PI["G5"]["cells"][k]
    a = c["arms"]
    rows.append([lab] + [ms(a[arm]["share"]) if arm in a else "--" for arm, _ in ARMS]
                + ["%.1f / %.1f / %.1f" % (np.mean(np.array(c["hh_single_share"])), np.min(c["hh_single_share"]), np.max(c["hh_single_share"]))])
write("tab_round1.tex", tab("l" + "r" * (len(ARMS) + 1), ["Cell"] + [b for _, b in ARMS] + ["Single restarts mean / min / max"], rows, resize=True))

# ---------------------------------------------------------------- earlier cells
rows = []
for k, lab in EARLY.items():
    a = PI["G3"]["cells"][k]["arms"]
    row = [lab, ms(a["rr_learned"]["share"]), ms(a["hh_binned_nug"]["share"]),
           ms(a["pi_centre"]["share"]) if "pi_centre" in a else "n/a", ms(a["pi_minimax"]["share"]),
           ms(a["pi_lsym"]["share"]), ms(a["pi_minimax_N"]["share"])]
    rows.append(row)
write("tab_earlier.tex", tab("lrrrrrr", ["Cell", "Reuse", "HH", "Regret rule", "Minimax rule", "Symmetric rule", "Minimax, unknown noise"], rows, resize=True))

# compact main version (with symmetric rule)
rows = []
mins = []
for k, lab in EARLY.items():
    a = PI["G3"]["cells"][k]["arms"]
    hh = np.mean(a["hh_binned_nug"]["share"])
    sy = np.array(a["pi_lsym"]["share"]); mm = np.array(a["pi_minimax"]["share"])
    has = "pi_centre" in a
    rg = np.array(a["pi_centre"]["share"]) if has else None
    rows.append([lab.replace("intermittent drivers", "int. dr.").replace("(upstream)", "(up.)").replace("rotation+offset", "rot.+offset"), "%.1f" % hh,
                 "%.1f (%.1f)" % (sy.mean(), sy.std(ddof=1)),
                 ("%.1f (%.1f)" % (rg.mean(), rg.std(ddof=1))) if has else "n/a",
                 "%.1f (%.1f)" % (mm.mean(), mm.std(ddof=1)),
                 "%.1f" % (sy.mean() - hh), ("%.1f" % (rg.mean() - hh)) if has else "n/a"])
    mins.append([lab, "%.1f" % sy.min(), ("%.1f" % rg.min()) if has else "n/a",
                 "%.1f" % np.array(a["pi_minimax_p"]["share"]).mean() if "pi_minimax_p" in a else "n/a",
                 "%.1f" % sy.mean()])
write("tab_earlier_main.tex", tab("lrrrrrr", ["Cell", "HH", "Sym. (sd)", "Regret (sd)", "Minimax (sd)", "Sym.$-$HH", "Reg.$-$HH"], rows, resize=True, fit=True))
write("tab_earlier_min.tex", tab("lrrrr", ["Cell", "Sym., worst seed", "Regret, worst seed", "Minimax, small $\\eta$ (exploratory), mean", "Sym., mean"], mins))

# ---------------------------------------------------------------- certificate coverage
H = PI3["H1"]
groups = [("GROT round 2 (G5)", "Initial, 4 cells"), ("H3 (GROT_rep)", "Fresh, 4 cells"), ("G3 units", "Earlier, 11 cells"), ("all", "All units")]
rows = []
for rule, rl in [("pi_lsym", "Symmetric rule"), ("pi_centre", "Regret rule"), ("pi_minimax", "Minimax rule")]:
    for gk, gl in groups:
        row = [rl if gk == groups[0][0] else "", gl]
        for variant in ["unw", "f1"]:
            e = H["%s|%s|%s" % (rule, gk, variant)]
            row += ["%.2f" % (e["strict"][0] / e["strict"][1]), "%.2f" % (e["noise_aware"][0] / e["noise_aware"][1])]
        e = H["%s|%s|f1" % (rule, gk)]
        row.append("%.2f" % e["median_ratio"])
        row.append("%d" % e["strict"][1])
        rows.append(row)
    rows.append("MID")
rows = rows[:-1]
write("tab_cert.tex", tab("llrrrrrr", ["Rule", "Units", "Strict", "Noise-aware", "Strict", "Noise-aware", "Bound/risk", "Triples"], rows, resize=True, pre="& & \\multicolumn{2}{c}{No reweighting} & \\multicolumn{3}{c}{Reweighted} & \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}"))

# ---------------------------------------------------------------- md-table helpers
def md_tables(md, heading_sub):
    lines = md.split("\n")
    idx = [i for i, l in enumerate(lines) if l.startswith("#") and heading_sub in l]
    assert idx, heading_sub
    i = idx[0] + 1
    tabs = []
    while i < len(lines):
        if lines[i].startswith("#") and i > idx[0] + 0 and lines[i].startswith("## "):
            break
        if lines[i].startswith("|"):
            blk = []
            while i < len(lines) and lines[i].startswith("|"):
                blk.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            tabs.append(blk)
        else:
            i += 1
    return tabs


def clean_cell(c):
    c = c.replace("**", "")
    for k, v in sorted(ALLCELL.items(), key=lambda kv: -len(kv[0])):
        if c == k:
            return esc(v)
    return esc(c)


# per-cell coverage table (PI3.md)
t = md_tables(PI3_MD, "Per-cell noise-aware (strict) coverage")[0]
rows = [[clean_cell(r[0]), r[1], r[2], r[3], r[4], r[5]] for r in t[2:]]
rows.insert(8, "MID")
write("tab_covcells.tex", tab("lrrrrr", ["Cell", "Units", "Minimax, reweighted", "Regret, reweighted", "Minimax, +misfit", "Regret, +misfit"], rows))

# ---------------------------------------------------------------- V1
V1 = PI3["V"]["V1"]
rows = []
for k, lab in list(GR.items()) + list(GRF.items()):
    kk = k
    c = V1[kk]
    rows.append([lab, "%d/5" % c["n_inside_f1"], "%d/5" % sum(c["inside_unw"]),
                 "%.2f--%.2f" % (min(c["identified_f1"]), max(c["identified_f1"])),
                 "%.2f--%.2f" % (min(c["measured"]), max(c["measured"])),
                 "%.2f--%.2f" % (min(x[0] for x in c["ci"]), max(x[1] for x in c["ci"]))])
write("tab_v1.tex", tab("lrrrrr", ["Cell", "Reweighted inside CI", "Unweighted inside CI", "Identified risk (reweighted)", "Measured risk", "Bootstrap 95\\% CI (range)"], rows))

# ---------------------------------------------------------------- V5
V5 = PI3["V"]["V5"]["per_cell"]
rows = []
for k, lab in [("GROT_E2o", GR["GROT_E2o"]), ("GROT_E1o", GR["GROT_E1o"]), ("GROT_E2o_rep", GRF["GROT_E2o_rep"]), ("GROT_E1o_rep", GRF["GROT_E1o_rep"])]:
    L = V5[k]
    rows.append([lab, "%d/5" % sum(x["certified"] for x in L),
                 ", ".join("%.2f" % x["lower_reuse"] for x in L), ", ".join("%.2f" % x["upper_centre"] for x in L),
                 ", ".join("%.2f" % x["measured_reuse"] for x in L), ", ".join("%.2f" % x["measured_centre"] for x in L)])
write("tab_v5.tex", tab("lrllll", ["Cell", "Certified", "Reuse lower bound", "Regret-rule upper bound", "Measured reuse", "Measured regret rule"], rows, resize=True))

# ---------------------------------------------------------------- V7 and G6
V7 = PI3["V"]["V7"]["cells"]
rows = []
for key, e in V7.items():
    w, n, rule = key.split("|")
    rows.append([w.replace("_", " "), n, {"minimax": "minimax", "centre": "regret", "extreme_lift": "extreme lift"}[rule],
                 "%.3f" % e["coverage_f1"], "%.3f" % e["coverage_unw"], "%.3f" % e["coverage_unw_vs_factual_target"],
                 "%.2f" % e["slack_f1_median"], "%d" % round(e["n_eff_median"])])
write("tab_v7.tex", tab("lllrrrrr", ["World", "n", "Rule", "Reweighted", "Unweighted (query target)", "Unweighted (factual target)", "Median slack", "Median $n_\\mathrm{eff}$"], rows, resize=True))

rows = []
byw = {}
for e in PI["G6"]:
    for mode in ["known", "unknownN"]:
        for rule, r in e["results"][mode].items():
            byw.setdefault((e["world"], mode, rule), []).append((e["n"], r["coverage"]))
names = {"minimax": "minimax", "extreme_lift": "extreme lift", "bm_lift": "random restart lift", "minimax_plus_skew": "minimax + skew"}
for world in ["full_rank", "q3_full_rank", "rank3_boundary", "rank2_sqrt_C2p_fails"]:
    for mode in ["known", "unknownN"]:
        for rule in ["minimax", "extreme_lift", "bm_lift", "minimax_plus_skew"]:
            v = sorted(byw[(world, mode, rule)])
            rows.append([world.replace("_C2p_fails", "").replace("_", " "), "known" if mode == "known" else "unknown", names[rule]] + ["%.3f" % c for _, c in v])
write("tab_g6.tex", tab("lllrrr", ["World", "Noise", "Rule", "$n=1000$", "$n=4000$", "$n=20000$"], rows))
write("tab_g6_body.tex", "".join(" & ".join(r) + " \\\\\n" for r in rows))

# ---------------------------------------------------------------- G1
rows = []
for w, g in PI["G1"].items():
    m = g["measured_r2"]; pop = g["population_pred_r2"]
    r = np.array(g["restarts_r4"])
    rows.append([w.replace("_", " "), "%.1f" % np.mean(m["oracle"]), "%.1f" % np.mean(m["reuse"]), "%.1f" % pop["pop_lsym"],
                 "%.1f" % np.mean(m["pi_minimax"]), "%.1f" % np.mean(m["pi_centre"]), "%.1f" % pop["pop_worst_lift"],
                 "%.1f / %.1f / %.1f" % (r.min(), np.median(r), r.max())])
write("tab_g1.tex", tab("lrrrrrrr", ["World", "Oracle", "Reuse", "Symmetric rule (pop.)", "Minimax rule", "Regret rule", "Worst lift (pop.)", "60 restarts min / med / max"], rows, resize=True))

# ---------------------------------------------------------------- G2 sets (privileged exact means)
rows = []
for k in ["E1o_P", "E1o_rd2", "E2o_P", "E2o_rd", "E2o_rd2", "MIS_E2o", "MIS_E2o_nooff"]:
    g = PI["G2"][k]
    row = [{"E2o_rd": "Cup, 2 intermittent drivers"}.get(k, EARLY.get(k, k))]
    for b in ["b1", "b8"]:
        row += ["%.2f" % g[b]["rel_width"], "%.2f" % g[b]["rel_width_p"]]
    row.append("%.2f" % g["b1"]["lam_min_over_scale"])
    rows.append(row)
write("tab_g2.tex", tab("lrrrrr", ["Cell", "1 bin: statistical relaxation", "1 bin: small relaxation", "8 bins: statistical", "8 bins: small", "$\\lambda_{\\min}(\\hat T)$/scale (1 bin)"], rows))


# ---------------------------------------------------------------- G4 tables
CAND = {"x": "$(1,x)$", "abs": "$(1,|x|)$", "x_x3": "$(1,x,x^3)$", "cubic": "cubic"}
for key, name in [("hand_affine100", "tab_g4_a.tex"), ("E1_nu50_gain_iid100", "tab_g4_b.tex")]:
    g = PI["G4"][key]
    rows = []
    for c, e in g["candidates"].items():
        lof = e["lack_of_fit"]
        if isinstance(lof, dict):
            t = lof["cv"]["t"]; p = lof["cv"]["p"]
        else:
            t = p = float("nan")
        rows.append([CAND[c], "%d" % e["q"], "%.3f" % e["tau_over_scale"], "%.3f" % e["tau_over_eta_n"], "%.3f" % e["eta_over_scale"],
                     "%.2f" % e["lam_min_T_over_scale"], "%.2f" % t, "%.3g" % p, "reject" if e["rejected"] else "keep"])
    write(name, tab("lrrrrrrrl", ["Candidate", "$q$", "$\\vartheta$/scale", "$\\vartheta/\\eta_n$", "$\\eta$/scale", "$\\lambda_{\\min}(\\hat T)$/scale", "CV $t$", "$p$", "Decision"], rows))
rows = []
for key in ["hand_affine100", "E1_nu50_gain_iid100"]:
    pr = PI["G4"][key]["prop9"]
    for c in pr["curve"]:
        rows.append([("hand-reach affine gain" if key == "hand_affine100" else "hand-reach gain, amplitude 0.5") if c["eps_over_gbar"] == 0 else "", "%.3f" % c["eps_over_gbar"], "%.3f" % c["B_pi_minimax"], "%.3f" % c["B_reuse"]])
    rows.append("MID")
write("tab_g4_curve.tex", tab("lrrr", ["Cell", "$\\varepsilon/\\bar g$", "Bound, minimax rule", "Bound, reuse"], rows[:-1]))
rows = []
sy = PI["G4"]["synth_d1"]["queries"]
for qn, q in sy.items():
    rows.append([qn.replace("_", " "), "(%.1f, %.1f)" % (q["a"], q["ap"]), "%.3f" % q["K_x"], "%.3f" % q["K_abs"], "%.3f" % q["L_union"], "%.4f / %.4f" % (q["wc_union_rule"]["x"], q["wc_union_rule"]["abs"]), "%.4f" % q["regret_lower_bound"]])
write("tab_g4_synth.tex", tab("llrrrrr", ["Query type", "$(a,a')$", "$K_x$", "$K_{|x|}$", "$L_{\\mathrm{union}}$", "Worst-case risk (x / abs)", "Regret lower bound"], rows))

# ---------------------------------------------------------------- derived numbers used in the text (tables/nums.tex)
NUMS = {}


def num(name, val, nd=2):
    NUMS[name] = ("%.*f" % (nd, val)).replace("-", "$-$") if isinstance(val, float) else str(val)


def breakdown(curve, g_bar, r_reuse):
    """Corrected breakdown: sqrt(B_eps(L_o)) + 2 eps = sqrt(identified reuse risk) (reuse risk can fall by 2 eps)."""
    xs = [c["eps_over_gbar"] for c in curve]
    f = [np.sqrt(c["B_pi_minimax"]) + 2 * c["eps_over_gbar"] * g_bar for c in curve]
    target = np.sqrt(r_reuse)
    for i in range(1, len(xs)):
        if f[i] >= target:
            return xs[i - 1] + (target - f[i - 1]) / (f[i] - f[i - 1]) * (xs[i] - xs[i - 1])
    return float("nan")


for key, tag in [("hand_affine100", "A"), ("E1_nu50_gain_iid100", "B")]:
    pr = PI["G4"][key]["prop9"]
    xb = breakdown(pr["curve"], pr["g_bar"], pr["reuse_identified_risk"])
    num("breakNew" + tag, xb, 4 if tag == "B" else 3)
    num("breakNewEps" + tag, xb * pr["g_bar"], 3 if tag == "A" else 4)
    num("breakOld" + tag, pr["eps_star_over_gbar"], 4 if tag == "B" else 3)

# symmetric versus regret
R1 = PI["G5"]["cells"]
d1 = [np.mean(R1[k]["arms"]["pi_centre"]["share"]) - np.mean(R1[k]["arms"]["pi_lsym"]["share"]) for k in GR]
dF = [np.mean(V6[k]["pi_centre"]) - np.mean(V6[k]["pi_lsym"]) for k in GRF]
num("regSymIlo", min(d1)); num("regSymIhi", max(d1)); num("regSymFlo", min(dF)); num("regSymFhi", max(dF))
mmx = [np.mean(R1[k]["arms"]["pi_minimax_p"]["share"]) - np.mean(R1[k]["arms"]["pi_lsym"]["share"]) for k in GR]
num("expMinSymMax", max(abs(x) for x in mmx))
E3 = PI["G3"]["cells"]
dm = {k: np.mean(E3[k]["arms"]["pi_minimax_p"]["share"]) - np.mean(E3[k]["arms"]["pi_lsym"]["share"]) for k in EARLY if "pi_minimax_p" in E3[k]["arms"]}
num("expMinSymEarlyLo", min(dm.values())); num("expMinSymEarlyHi", max(dm.values()))
num("symSdFlo", min(np.std(V6[k]["pi_lsym"], ddof=1) for k in GRF)); num("symSdFhi", max(np.std(V6[k]["pi_lsym"], ddof=1) for k in GRF))
num("symSdIhi", max(np.std(R1[k]["arms"]["pi_lsym"]["share"], ddof=1) for k in GR))
# earlier cells: symmetric vs regret
both = [k for k in EARLY if "pi_centre" in E3[k]["arms"]]
sym_m = {k: np.mean(E3[k]["arms"]["pi_lsym"]["share"]) for k in both}
reg_m = {k: np.mean(E3[k]["arms"]["pi_centre"]["share"]) for k in both}
NUMS["earlyRegBetter"] = str(sum(reg_m[k] - sym_m[k] > 1 for k in both))
NUMS["earlySymBetter"] = str(sum(sym_m[k] - reg_m[k] > 1 for k in both))
NUMS["earlyTie"] = str(sum(abs(sym_m[k] - reg_m[k]) <= 1 for k in both))
NUMS["earlyBoth"] = str(len(both))
sd_s = {k: np.std(E3[k]["arms"]["pi_lsym"]["share"], ddof=1) for k in both}
sd_r = {k: np.std(E3[k]["arms"]["pi_centre"]["share"], ddof=1) for k in both}
NUMS["earlySymSmallerSd"] = str(sum(sd_s[k] < sd_r[k] for k in both))
num("earlySymSdMax", max(sd_s.values()), 1); num("earlyRegSdMax", max(sd_r.values()), 1)
sym_hh = {k: np.mean(E3[k]["arms"]["pi_lsym"]["share"]) - np.mean(E3[k]["arms"]["hh_binned_nug"]["share"]) for k in EARLY}
NUMS["earlySymWithinTwo"] = str(sum(abs(v) <= 2 for v in sym_hh.values()))
NUMS["earlySymAbove"] = str(sum(v > 2 for v in sym_hh.values()))
NUMS["earlySymBelow"] = str(sum(v < -2 for v in sym_hh.values()))
num("earlySymWorst", min(sym_hh.values()), 1); num("earlySymBest", max(sym_hh.values()), 1)
reg_hh = {k: reg_m[k] - np.mean(E3[k]["arms"]["hh_binned_nug"]["share"]) for k in both}
NUMS["earlyRegBelowTwo"] = str(sum(v < -2 for v in reg_hh.values()))
num("rotOnlyRegMin", float(np.min(E3["MIS_E2o_nooff"]["arms"]["pi_centre"]["share"])), 1)
num("rotOnlySymMin", float(np.min(E3["MIS_E2o_nooff"]["arms"]["pi_lsym"]["share"])), 1)
# symmetric rule against the pre-specified fresh-data criteria (analogue of V6)
rows = []
for k, lab in GRF.items():
    c = V6[k]
    sy = np.array(c["pi_lsym"]); hmin = np.array(c["hh_single_min"])
    a = np.mean(sy) - c["hh_single_pooled"]["mean"]
    b = np.mean(sy) - np.mean(c["hh_binned_nug"])
    d = np.mean(sy - hmin)
    thr = 5 if ("off" in k or "weak" in k) else 20
    rows.append([lab, "%+.2f" % a, "%+.2f" % b, "%.2f" % np.std(sy, ddof=1), "%.1f" % d, "%d" % thr,
                 "yes" if (a >= 2 and b >= -1 and np.std(sy, ddof=1) <= 1.5 and d >= thr) else "no"])
write("tab_sym_v6.tex", tab("lrrrrrl", ["Cell", "(a) vs mean restart", "(b) vs HH", "(c) seed sd", "(d) vs worst restart", "(d) threshold", "All met"], rows))
# per-cell coverage ranges
na_all, st_all = [], []
for r in md_tables(PI3_MD, "Per-cell noise-aware (strict) coverage")[0][2:]:
    for cidx in (2, 3):
        m = re.match(r"([0-9.]+) \(([0-9.]+)\)", r[cidx])
        if m:
            na_all.append(float(m.group(1))); st_all.append(float(m.group(2)))
num("covNaLo", min(na_all)); num("covNaHi", max(na_all)); num("covStLo", min(st_all)); num("covStHi", max(st_all))
# reweighting diagnostics on the eight gain-rotation cells (fold C)
import glob
neff, wmax, clipped = [], [], []
for cell in list(GR) + list(GRF):
    for f in glob.glob(os.path.join(RES, "raw", "pi3cert_%s_s[0-9].json" % cell)):
        for b in [x for x in json.load(open(f))["per_bin"] if x]:
            if not b.get("F1"):
                continue
            F = b["F1"]["C"]
            neff.append(F["n_eff"] / F["n0"]); wmax.append(F["w_max"]); clipped.append(F["frac_clipped"])
neff = np.array(neff)
num("neffMed", float(np.median(neff)), 3); num("neffMin", float(neff.min()), 3); num("neffQ", float(np.quantile(neff, 0.1)), 3)
num("wmaxMed", float(np.median(wmax)), 1)
cellmed = []
for cell in list(GR) + list(GRF):
    v = []
    for f in glob.glob(os.path.join(RES, "raw", "pi3cert_%s_s[0-9].json" % cell)):
        v += [b["F1"]["C"]["n_eff"] / b["F1"]["C"]["n0"] for b in json.load(open(f))["per_bin"] if b and b.get("F1")]
    cellmed.append(np.median(v))
num("neffCellLo", min(cellmed)); num("neffCellHi", max(cellmed))
# ---------------------------------------------------------------- G2 expectations (parsed from PI.md) and G5 interval statistics
def lead(x):
    return float(re.match(r"-?[0-9.]+", x.strip()).group(0))


g2t = md_tables(PI_MD, "G2: existing real cells")
sc = [b for b in g2t if b[0][0] == "cell" and "L_sym (spec)" in b[0]][0][2:]
wid = [b for b in g2t if b[0][0] == "cell" and "rel. width" in b[0]][0][2:]
rows = []
mm_hh, rg_hh, mmp_hh, rgp_hh, sy_hh = [], [], [], [], []
for r, w in zip(sc, wid):
    hh = float(re.search(r"mean ([-0-9.]+)", r[8]).group(1))
    vals = {n: lead(r[i]) for n, i in [("sym", 2), ("mm", 3), ("mmp", 4), ("rg", 5), ("rgp", 6)]}
    mm_hh.append(vals["mm"] - hh); rg_hh.append(vals["rg"] - hh); mmp_hh.append(vals["mmp"] - hh)
    rgp_hh.append(vals["rgp"] - hh); sy_hh.append(vals["sym"] - hh)
    rows.append([clean_cell(r[0]).replace("E2o\\_rd", "Cup, 2 intermittent drivers") if r[0] == "E2o_rd" else clean_cell(r[0]),
                 "%.2f" % lead(w[5]), "%.2f" % lead(w[7]), "%+.1f" % mm_hh[-1], "%+.1f" % rg_hh[-1], "%+.1f" % mmp_hh[-1],
                 "%+.1f" % rgp_hh[-1], "%+.1f" % sy_hh[-1]])
write("tab_g2_expect.tex", tab("lrrrrrrr", ["Cell (1 bin, exact means)", "Rel. width, prescribed $\\eta$", "Rel. width, small $\\eta$", "Minimax $-$ HH, prescribed $\\eta$", "Regret $-$ HH, prescribed $\\eta$", "Minimax $-$ HH, small $\\eta$", "Regret $-$ HH, small $\\eta$", "Sym. $-$ HH"], rows, resize=True))
num("g2MmLo", min(abs(x) for x in mm_hh), 1); num("g2MmHi", max(abs(x) for x in mm_hh), 1)
NUMS["g2RgWithinOne"] = str(sum(abs(x) <= 1 for x in rg_hh)); NUMS["g2MmpWithinOne"] = str(sum(abs(x) <= 1 for x in mmp_hh))
NUMS["g2RgpWithinOne"] = str(sum(abs(x) <= 1 for x in rgp_hh)); NUMS["g2SymSixFifteen"] = str(sum(-15 <= x <= -6 for x in sy_hh))
wd_n = [lead(w[5]) for w in wid]; wd_p = [lead(w[7]) for w in wid]
num("g2WidthLo", min(wd_n)); num("g2WidthHi", max(wd_n)); num("g2WidthPLo", min(wd_p)); num("g2WidthPHi", max(wd_p))
g5t = [b for b in md_tables(PI_MD, "G5: gain-plus-rotate") if "median interval width / measured risk (eta_n)" in b[0]][0][1:] if False else None
g5blk = [b for b in md_tables(PI_MD, "G5: gain-plus-rotate cells") if any("measured inside interval" in c for c in b[0])]
if g5blk:
    rows5 = [r for r in g5blk[0][2:] if r[1] in ("pi_lsym", "pi_centre", "pi_minimax", "reuse", "hh_lift")]
    w = [lead(r[4]) for r in rows5]; ins = [lead(r[3]) for r in rows5]
    num("g5WidthLo", min(w)); num("g5WidthHi", max(w)); num("g5InPLo", min(ins)); num("g5InPHi", max(ins))
    reuse_in = [lead(r[3]) for r in rows5 if r[1] == "reuse"]
    num("g5ReuseInPHi", max(reuse_in))
    ww = {a: [lead(r[4]) for r in rows5 if r[1] == a] for a in ("pi_centre", "hh_lift")}
    num("g5RegWLo", min(ww["pi_centre"])); num("g5RegWHi", max(ww["pi_centre"])); num("g5HHWLo", min(ww["hh_lift"])); num("g5HHWHi", max(ww["hh_lift"]))
# per-seed picture: Hildreth-Houck predictor against the regret and symmetric rules (fresh cells)
hh_over_reg = hh_over_sym = 0; tot = 0; mx = 0.0
for k in GRF:
    c = V6[k]
    for h, rg, sy in zip(c["hh_binned_nug"], c["pi_centre"], c["pi_lsym"]):
        tot += 1; hh_over_reg += h > rg; hh_over_sym += h > sy; mx = max(mx, h - rg)
NUMS["hhOverRegCount"] = str(hh_over_reg); NUMS["hhOverSymCount"] = str(hh_over_sym); NUMS["hhSeedTotal"] = str(tot); num("hhOverRegMax", mx, 1)
# regret and symmetric on the worst regret seed of the rotation-only cell
a = E3["MIS_E2o_nooff"]["arms"]; i = int(np.argmin(a["pi_centre"]["share"]))
num("rotOnlySymSameSeed", float(a["pi_lsym"]["share"][i]), 1)
# initial-study reuse values
num("reuseInitLo", min(np.mean(R1[k]["arms"]["rr_learned"]["share"]) for k in ("GROT_E2o", "GROT_E1o")), 1)
num("reuseInitHi", max(np.mean(R1[k]["arms"]["rr_learned"]["share"]) for k in ("GROT_E2o", "GROT_E1o")), 1)
# initial-study S4 margins

na, wa = [], []
for f in glob.glob(os.path.join(RES, "raw", "pi3cert_*_s[0-9].json")):
    for b in json.load(open(f))["per_bin"]:
        if b and b.get("F1"):
            na.append(b["F1"]["C"]["n_eff"] / b["F1"]["C"]["n0"]); wa.append(b["F1"]["C"]["w_max"])
num("neffAllMed", float(np.median(na)), 3); num("neffAllMin", float(np.min(na)), 3); num("wmaxAllMed", float(np.median(wa)), 1)
open(os.path.join(OUT, "nums.tex"), "w").write("".join("\\newcommand{\\%s}{%s}\n" % (k.replace("2", "Two").replace("5", "Five"), v) for k, v in sorted(NUMS.items())))
print({k: v for k, v in NUMS.items()})

print("tables written:", sorted(os.listdir(OUT)))
