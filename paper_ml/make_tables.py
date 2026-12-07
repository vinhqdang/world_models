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


def tab(colspec, header, rows, small=True, resize=False, pre=None):
    s = ""
    if resize:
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
    rows.append([lab, "%.1f" % np.mean(c["pi_centre"]), "%.1f" % np.mean(c["hh_binned_nug"]),
                 "%.1f [%.1f, %.1f]" % (p["mean"], p["min"], p["max"]), "%.1f" % np.mean(c["pi_minimax"]),
                 "%.1f" % np.mean(c["oracle_kernel_lm"]), "%.1f" % np.mean(c["rr_learned"]),
                 "%.2f" % c["seed_sd"]["pi_centre"], "%.1f" % c["seed_sd"]["hh_binned_nug"]])
write("tab_fresh.tex", tab("lrrrrrrrr", ["Cell", "Regret", "Shipped", "Restarts", "Minimax", "Oracle", "Reuse", "sd R", "sd S"], rows, resize=True))

rows = []
for k, lab in GRF.items():
    cr = V6[k]["criteria"]
    rows.append([lab, "%+.2f" % cr["a"]["value"], "%+.2f" % cr["b"]["value"], "%.2f" % cr["c"]["value"],
                 "%.1f" % cr["d"]["value"], "%d" % (20 if "off" not in k and "weak" not in k else 5),
                 "pass" if cr["all"] else "fail"])
write("tab_v6.tex", tab("lrrrrrl", ["Cell", "(a) vs mean restart", "(b) vs shipped", "(c) seed sd", "(d) vs worst restart", "(d) threshold", "Passes"], rows))


# fresh-data full arms table
FARMS = [("rr_learned", "Reuse"), ("hh_global", "Global HH"), ("hh_binned_nug", "Shipped HH"), ("pi_minimax", "Minimax rule"),
         ("pi_centre", "Regret rule"), ("pi_lsym", "Symmetric rule"), ("oracle_kernel_lm", "Kernel oracle")]
rows = []
for k, lab in GRF.items():
    c = V6[k]
    rows.append([lab] + [ms(c[a]) for a, _ in FARMS])
write("tab_fresh_full.tex", tab("l" + "r" * len(FARMS), ["Cell"] + [b for _, b in FARMS], rows, resize=True))

# ---------------------------------------------------------------- first-round cells
ARMS = [("trained", "Blind rule"), ("rr_learned", "Reuse"), ("hh_global", "Global HH"), ("hh_binned_nug", "Shipped HH"),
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
write("tab_earlier.tex", tab("lrrrrrr", ["Cell", "Reuse", "Shipped HH", "Regret rule", "Minimax rule", "Symmetric rule", "Minimax, unknown noise"], rows, resize=True))

# compact main version
rows = []
for k, lab in EARLY.items():
    a = PI["G3"]["cells"][k]["arms"]
    hh = np.mean(a["hh_binned_nug"]["share"])
    rows.append([lab, "%.1f" % np.mean(a["rr_learned"]["share"]), "%.1f" % hh,
                 ("%.1f (%.1f)" % (np.mean(a["pi_centre"]["share"]), np.std(a["pi_centre"]["share"], ddof=1))) if "pi_centre" in a else "n/a",
                 "%.1f (%.1f)" % (np.mean(a["pi_minimax"]["share"]), np.std(a["pi_minimax"]["share"], ddof=1)),
                 "%.1f" % (np.mean(a["pi_centre"]["share"]) - hh) if "pi_centre" in a else "n/a",
                 "%.1f" % (np.mean(a["pi_minimax"]["share"]) - hh)])
write("tab_earlier_main.tex", tab("lrrrrrr", ["Cell", "Reuse", "HH", "Regret (sd)", "Minimax (sd)", "Reg.$-$HH", "Min.$-$HH"], rows, resize=True))

# ---------------------------------------------------------------- certificate coverage
H = PI3["H1"]
groups = [("GROT round 2 (G5)", "First round, 4 cells"), ("H3 (GROT_rep)", "Fresh data, 4 cells"), ("G3 units", "Earlier cells, 11 cells"), ("all", "All units")]
rows = []
for rule, rl in [("pi_minimax", "Minimax rule"), ("pi_centre", "Regret rule")]:
    for gk, gl in groups:
        row = [rl if gk == groups[0][0] else "", gl]
        for variant in ["unw", "f1"]:
            e = H["%s|%s|%s" % (rule, gk, variant)]
            row += ["%.2f" % (e["strict"][0] / e["strict"][1]), "%.2f" % (e["noise_aware"][0] / e["noise_aware"][1])]
        e = H["%s|%s|f1" % (rule, gk)]
        row.append("%d" % e["strict"][1])
        rows.append(row)
    rows.append("MID")
rows = rows[:-1]
write("tab_cert.tex", tab("llrrrrr", ["Rule", "Units", "Strict", "Noise-aware", "Strict", "Noise-aware", "Triples"], rows, resize=True, pre="& & \\multicolumn{2}{c}{No reweighting} & \\multicolumn{2}{c}{Reweighted} & \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}"))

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
    write(name, tab("lrrrrrrrl", ["Candidate", "$q$", "$\\tau$/scale", "$\\tau/\\eta_n$", "$\\eta$/scale", "$\\lambda_{\\min}(\\hat T)$/scale", "CV $t$", "$p$", "Decision"], rows))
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

print("tables written:", sorted(os.listdir(OUT)))
