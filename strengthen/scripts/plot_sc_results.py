"""Result figures of paper_sc/main.tex (Figs. 5-8 and the exploratory speed-up figure).

Every confirmatory figure reads the finished v4.4 outputs (strengthen/out_v44/ merged summaries) and the per-unit JSON files of
strengthen/out_v42/ (read-only). Thresholds are imported from strengthen/scripts/decide_v4_4.py, never typed in here. Each
function asserts that the per-unit files reproduce the merged summary numbers it plots, so a mismatch stops the run.

Figures (PDF in paper_sc/figs/results/, plus a 150-dpi PNG with the same stem for checking):
  fig5_finite_n      identified-risk relative error of NL3b (linear basis, 5 seeds 10-14) at n = 20 000, 80 000, 320 000 on
                     log-log axes: seed mean with 95 % seed-bootstrap interval and the individual seeds. NL3-poly2 (the A1-failing
                     poly2 basis on the NL3 world) at n = 20 000 only, because the n-sweep was run for NL3b alone. Horizontal
                     dashed lines at the 3 % (N1) and 5 % (N4, NL3-poly2) thresholds; dotted lines at the population tolerances.
  fig6_coverage      left: coverage of the betting bound (filled) and of the asymptotic CLT bound (open) for the four non-trivial
                     rules (L_id, centre, minimax, zero-skew) on the 40 gain-rotation units; L_id by n (worst of the three
                     in-model worlds) and for the misspecified world; dm_control at n_C = 4 000 (four cells pooled, 20 units per
                     rule) plus the nonlinear R-NL cell. Dashed line at the nominal 0.95; exceedance counts printed beside each
                     row. Right: median ratio of the bound to the measured risk on the same rows (log scale), with the vacuity
                     guard C_VAC = 3 as a dashed line.
  fig7_dm_shares     dm_control shares 100 (R_blind - R) / R_blind per cell (R-MD, R-GO, F-MD, F-GO left; R-NL right) for the
                     arms oracle, L_id, HH single, HH best-of-4 and reuse, mean over seeds 0-4 with the seed range; the blind arm
                     is the zero reference line. Dashed line at the D1 oracle threshold (10 %) on the left panel.
  fig8_g2f_ceiling   G2F primary design (pair 1, 25 folds). Left: per fold, the privileged-oracle share and the PI-UN share
                     against the shrunk-reuse share, with the diagonal and the registered +2 share-point line. Right: histograms
                     over folds of oracle minus shrunk reuse (headroom) and PI-UN minus shrunk reuse, with the +2 line.
  figS_fast          exploratory: time per pair, generic SDP against fibre solver, by n (log-log), and total time against the
                     number of query pairs (reads strengthen/out_fast/bench_fastsdp.json).

Do not run before the confirmatory run has ended (it reads out_v44/).
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
V42 = os.path.join(ROOT, "strengthen", "out_v42")
V44 = os.path.join(ROOT, "strengthen", "out_v44")
OUT = os.path.join(HERE, "..", "..", "paper_sc", "figs", "results")
sys.path.insert(0, HERE)
import decide_v4_4 as DEC  # noqa: E402  (thresholds of PREREG_v4_4.md; read, not copied)

# Okabe-Ito, fixed arm -> colour map (same arm, same colour in every figure)
COL = {"oracle": "#0072B2", "lid": "#E69F00", "hh1": "#009E73", "hh4": "#D55E00", "reuse": "#CC79A7",
       "blind": "#56B4E9", "piun": "#000000", "centre": "#009E73", "minimax": "#D55E00", "zc": "#000000"}
MK = {"oracle": "o", "lid": "s", "hh1": "^", "hh4": "D", "reuse": "v", "blind": "x", "piun": "^"}
GREY = "0.45"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.2, "lines.markersize": 4,
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(out_dir, name + ".png"), dpi=150, bbox_inches="tight", pad_inches=0.02)


def _jl(pattern):
    return [json.load(open(f)) for f in sorted(glob.glob(pattern))]


def _seed_ci(vals, B=2000, seed=31):
    """Percentile 95 % interval of the mean over seeds (seed bootstrap; same BOOT_SEED as the decision code)."""
    rng = np.random.default_rng(seed)
    v = np.asarray(vals, float)
    idx = rng.integers(0, len(v), size=(B, len(v)))
    m = v[idx].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def _check(name, a, b, tol=1e-6):
    if not np.isclose(a, b, rtol=0, atol=tol):
        raise AssertionError(f"{name}: unit files give {a!r}, merged summary gives {b!r}")


# ---------------------------------------------------------------------------------------------------------------- fig 5
def fig5_finite_n(out_dir):
    plt = _plt()
    S = json.load(open(os.path.join(V44, "summary.json")))
    w1s = S["w1"]
    W1 = {(r["world"], r["seed"]): r for r in _jl(os.path.join(V42, "w1", "*.json"))}
    seeds = [10, 11, 12, 13, 14]
    ns = ["20000", "80000", "320000"]
    x = np.array([int(n) for n in ns], float)
    E = np.array([[W1[("NL3b", s)]["sweep"][n]["relerr_abs"] for n in ns] for s in seeds])   # seeds x n
    P = np.array([W1[("NL3", s)]["bases"]["poly2"]["relerr_abs"] for s in seeds])              # NL3-poly2, n = 20 000
    _check("NL3b relerr n=20k", E[:, 0].mean(), w1s["nl3b_relerr_n20k"])
    _check("NL3b relerr n=80k", E[:, 1].mean(), w1s["nl3b_relerr_by_n"]["80000"])
    _check("NL3b relerr n=320k", E[:, 2].mean(), w1s["nl3b_relerr_by_n"]["320000"])
    _check("NL3-poly2 relerr n=20k", P.mean(), w1s["nl3_gen_relerr_n20k"])

    m = E.mean(axis=0)
    ci = np.array([_seed_ci(E[:, j]) for j in range(len(ns))])
    mp = P.mean()
    cip = _seed_ci(P)
    tol_lid = DEC.pop_tol(w1s["nl3b_pop_se"])
    tol_poly = DEC.pop_tol(w1s["nl3_gen_pop_se"])

    fig, ax = plt.subplots(figsize=(3.3, 2.9))
    for s_i in range(len(seeds)):
        ax.plot(x * 1.0, E[s_i] * 100, ls="none", marker="o", ms=2, color=COL["lid"], alpha=0.35, label=None)
    ax.errorbar(x, m * 100, yerr=[(m - ci[:, 0]) * 100, (ci[:, 1] - m) * 100], color=COL["lid"], marker="s", ms=4,
                capsize=2, lw=1.2, label="NL3b, linear basis (mean, 95 % seed bootstrap)")
    ax.errorbar([20000.0], [mp * 100], yerr=[[(mp - cip[0]) * 100], [(cip[1] - mp) * 100]], color="black", marker="D",
                ms=3.5, capsize=2, lw=1.0, ls="none", label="NL3-poly2, n = 20 000 only (A1 fails)")
    for xi, mi in zip(x, m):
        ax.annotate(f"{mi * 100:.1f} %", (xi, mi * 100), textcoords="offset points", xytext=(5, -2), fontsize=6.5)
    from matplotlib.lines import Line2D
    ax.axhline(DEC.W1_N_TOL * 100, ls="--", color=GREY, lw=0.8)
    ax.axhline(DEC.W1_GEN_N_TOL * 100, ls="--", color=GREY, lw=0.8)
    ax.axhline(tol_lid * 100, ls=":", color=GREY, lw=0.8)
    ax.text(x[-1] * 1.06, tol_lid * 100 * 1.04, f"pop. tol. NL3b {tol_lid * 100:.2f} %", fontsize=6, color=GREY,
            va="bottom", ha="right")
    ax.axhline(tol_poly * 100, ls=":", color=GREY, lw=0.8)
    ax.text(x[-1] * 1.06, tol_poly * 100 * 1.04, f"pop. tol. NL3-poly2 {tol_poly * 100:.2f} %", fontsize=6,
            color=GREY, va="bottom", ha="right")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([20000, 80000, 320000])
    ax.set_xticklabels(["2×10⁴", "8×10⁴", "3.2×10⁵"])
    ax.minorticks_off()
    ax.set_yticks([1, 2, 3, 5, 10, 20, 50])
    ax.set_yticklabels(["1", "2", "3", "5", "10", "20", "50"])
    ax.set_ylim(0.8, 60)
    ax.set_xlim(14000, 480000)
    ax.set_xlabel("sample size n (log scale)")
    ax.set_ylabel("identified-risk relative error (%)")
    ax.grid(False)
    handles, labs = ax.get_legend_handles_labels()
    handles += [Line2D([], [], ls="--", color=GREY, lw=0.8),
                Line2D([], [], ls="--", color=GREY, lw=0.8),
                Line2D([], [], ls=":", color=GREY, lw=0.8)]
    labs += [f"N1 threshold {DEC.W1_N_TOL * 100:g} % (n = 20 000)",
             f"N4 threshold {DEC.W1_GEN_N_TOL * 100:g} % (NL3-poly2)",
             "population tolerances (dotted)"]
    ax.legend(handles, labs, loc="upper right", frameon=False, handletextpad=0.4, borderaxespad=0.2, fontsize=6.3)
    fig.tight_layout()
    _save(fig, out_dir, "fig5_finite_n")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------- fig 6
def _fig6_rows():
    """Rows of fig 6: dicts with coverage (BET, CLT), median bound/risk ratio (BET, CLT), exceedance count."""
    rows = []

    def add(group, label, color, bet, clt, rb, rc, exc, n):
        rows.append(dict(group=group, label=label, color=color, bet=bet, clt=clt, rb=rb, rc=rc, exc=exc, n=n))

    # gain-rotation units (GROT): 8 cells x 5 fit seeds; rules are the non-trivial arms of the summary
    G = _jl(os.path.join(V42, "grot", "*.json"))
    S3 = json.load(open(os.path.join(V44, "summary_w3x.json")))["summary"]
    for arm, label, key in (("pi_lsym", "L_id", "pi_lsym"), ("pi_centre", "centre (d = 2)", "pi_centre"),
                            ("pi_minimax", "minimax", "pi_minimax"), ("zc", "zero-skew", "zc")):
        es = [r["rules"][arm] for r in G if arm in r["rules"]]
        bet = np.mean([e["ucb"]["BET"] >= e["measured"] for e in es])
        clt = np.mean([e["ucb"]["CLT"] >= e["measured"] for e in es])
        rb = np.median([e["ucb"]["BET"] / e["measured"] for e in es])
        rc = np.median([e["ucb"]["CLT"] / e["measured"] for e in es])
        exc = int(sum(e["g_exceed"] for e in es))
        if key in S3["median_ratio_nt"]:
            _check(f"GROT median ratio BET {arm}", rb, S3["median_ratio_nt"][key])
        add("GROT", label, COL["lid"] if arm == "pi_lsym" else COL[{"pi_centre": "centre", "pi_minimax": "minimax",
                                                                     "zc": "zc"}[arm]], bet, clt, rb, rc, exc, len(es))
    # synthetic worlds (L_id): in-model worst over gauss / uniform / t3clip; misspecified world
    W3 = {}
    for f in glob.glob(os.path.join(V42, "w3s", "*.json")):
        d = json.load(open(f))
        W3[(d["L_id"]["world"], d["L_id"]["n"])] = d["L_id"]
    for n in (200, 1000, 5000, 20000):
        inm = [W3[(w, n)] for w in ("gauss", "uniform", "t3clip")]
        add("synthetic", f"n = {n:,}", COL["lid"],
            min(v["coverage"]["BET"] for v in inm), min(v["coverage"]["CLT"] for v in inm),
            float(np.median([v["ratio_median"]["BET"] for v in inm])),
            float(np.median([v["ratio_median"]["CLT"] for v in inm])),
            int(sum(v["g_exceed_reps"] for v in inm)), 3 * 1000)
    for n in (200, 1000, 5000, 20000):
        v = W3[("misspec", n)]
        add("misspec", f"n = {n:,}", COL["lid"], v["coverage"]["BET"], v["coverage"]["CLT"],
            v["ratio_median"]["BET"], v["ratio_median"]["CLT"], int(v["g_exceed_reps"]), 1000)
    # dm_control certificate at n_C = 4000: four pooled cells (R-MD, R-GO, F-MD, F-GO) and the nonlinear cell R-NL
    D = _jl(os.path.join(V42, "dm", "*.json"))
    nmax = "4000"
    S3d = S3["median_ratio_dm"]

    def dm_rule(rule, cells):
        es = [r["cert"][rule] for r in D if r["cell"] in cells]
        bet = np.mean([e["by_n"][nmax]["BET"] >= e["measured"] for e in es])
        clt = np.mean([e["by_n"][nmax]["CLT"] >= e["measured"] for e in es])
        rb = np.median([e["by_n"][nmax]["BET"] / e["measured"] for e in es])
        rc = np.median([e["by_n"][nmax]["CLT"] / e["measured"] for e in es])
        return bet, clt, rb, rc, int(sum(e["g_exceed"] for e in es)), len(es)

    for rule, label, col in (("L_id", "L_id", COL["lid"]), ("centre", "centre", COL["centre"]),
                             ("minimax", "minimax", COL["minimax"]), ("zc", "zero-skew", COL["zc"])):
        bet, clt, rb, rc, exc, n = dm_rule(rule, DEC.D_CELLS)
        if rule == "L_id":
            _check("dm median ratio L_id n_C=4000", rb, S3d["L_id"])
        add("dm", label, col, bet, clt, rb, rc, exc, n)
    bet, clt, rb, rc, exc, n = dm_rule("L_id", ("R-NL",))
    add("dm", "L_id, R-NL cell", COL["lid"], bet, clt, rb, rc, exc, n)
    return rows


def fig6_coverage(out_dir):
    plt = _plt()
    from matplotlib.lines import Line2D
    rows = _fig6_rows()
    headers = {"GROT": "GROT (gain-rotation)", "synthetic": "synthetic in-model", "misspec": "misspecified",
               "dm": "dm_control (n_C = 4 000)"}
    ypos, labels, ylab_bold, groups = [], [], [], []
    y = 0.0
    last = None
    for r in rows:
        if r["group"] != last:
            if last is not None:
                y -= 0.5
            labels.append(headers[r["group"]])
            ypos.append(y)
            ylab_bold.append(True)
            y -= 1.0
            last = r["group"]
        labels.append(r["label"])
        ypos.append(y)
        ylab_bold.append(False)
        r["y"] = y
        y -= 1.0

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.0, 4.4), sharey=True, gridspec_kw=dict(wspace=0.08))
    for r in rows:
        axa.plot([r["bet"]], [r["y"]], marker="o", ms=4.5, color=r["color"], ls="none")
        axa.plot([r["clt"]], [r["y"]], marker="o", ms=4.5, mfc="white", mec=r["color"], ls="none", mew=1.0)
        axa.text(1.06, r["y"], f"exc {r['exc']}", fontsize=6.5, va="center", ha="left", color="0.25")
        axb.plot([r["rb"]] if r["rb"] > 0 else [], [r["y"]] if r["rb"] > 0 else [], marker="o", ms=4.5,
                 color=r["color"], ls="none")
        axb.plot([r["rc"]] if r["rc"] > 0 else [], [r["y"]] if r["rc"] > 0 else [], marker="o", ms=4.5, mfc="white",
                 mec=r["color"], ls="none", mew=1.0)
        for key, yy in (("rb", 0.0), ("rc", 0.0)):
            if r[key] <= 0:
                axb.plot([0.44], [r["y"]], marker="x", ms=3.5, color="0.3", ls="none", mew=0.8, clip_on=False)
    axa.axvline(DEC.C_POOLED, ls="--", color=GREY, lw=0.8)
    axa.text(DEC.C_POOLED - 0.01, y + 0.6, "nominal 0.95", fontsize=6, color=GREY, ha="right", va="bottom")
    axa.set_xlim(-0.03, 1.2)
    axa.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axa.set_xlabel("coverage (UCB ≥ measured risk)")
    axa.set_yticks(ypos)
    axa.set_yticklabels(labels)
    for t, b in zip(axa.get_yticklabels(), ylab_bold):
        if b:
            t.set_fontweight("bold")
    axa.set_ylim(min(ypos) - 0.7, max(ypos) + 0.8)
    axb.set_xscale("log")
    axb.set_xlim(0.5, 40)
    axb.set_xticks([0.5, 1, 2, 5, 10, 20])
    axb.set_xticklabels(["0.5", "1", "2", "5", "10", "20"])
    axb.minorticks_off()
    axb.axvline(DEC.C_VAC, ls="--", color=GREY, lw=0.8)
    axb.text(DEC.C_VAC * 1.08, max(ypos) + 0.6, f"vacuity guard {DEC.C_VAC:g}", fontsize=6, color=GREY, va="bottom")
    axb.set_xlabel("median UCB / measured risk (log scale)")
    handles = [Line2D([], [], marker="o", ls="none", color="black", ms=4.5, label="betting bound (BET)"),
               Line2D([], [], marker="o", ls="none", mfc="white", mec="black", ms=4.5, mew=1.0,
                      label="asymptotic bound (CLT)"),
               Line2D([], [], ls="--", color=GREY, lw=0.8, label="nominal 0.95 (left) / vacuity guard (right)"),
               Line2D([], [], marker="x", ls="none", color="0.3", ms=3.5, mew=0.8,
                      label="median ratio < 0 (not drawn)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.subplots_adjust(bottom=0.2)
    _save(fig, out_dir, "fig6_coverage")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------- fig 7
def fig7_dm_shares(out_dir):
    plt = _plt()
    from matplotlib.lines import Line2D
    U = {(r["cell"], r["seed"]): r for r in _jl(os.path.join(V42, "dm", "*.json"))}
    seeds = [0, 1, 2, 3, 4]
    SS = json.load(open(os.path.join(V44, "summary.json")))["sim"]["cells"]
    SS["R-NL"] = json.load(open(os.path.join(V44, "summary.json")))["sim"]["nl_cell"]
    arms = [("oracle", "oracle", "oracle"), ("L_id", "L_id", "lid"), ("hh_single", "HH single", "hh1"),
            ("hh_best4", "HH best-of-4", "hh4"), ("reuse", "reuse (= shrunk reuse)", "reuse")]
    cell_sets = [(DEC.D_CELLS, "identification cells (dm_control, D1-D3)"), (("R-NL",), "nonlinear cell (D_NL)")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), sharey=True, gridspec_kw=dict(width_ratios=[4, 1], wspace=0.08))
    off = np.linspace(-0.32, 0.32, len(arms))
    for ax, (cells, title) in zip(axes, cell_sets):
        for ci, cell in enumerate(cells):
            for ai, (key, _, ck) in enumerate(arms):
                vals = np.array([U[(cell, s)]["share"][key] for s in seeds])
                if key in ("oracle", "L_id", "reuse"):
                    skey = {"oracle": "oracle_share", "L_id": "lid_share", "reuse": "reuse_share"}[key]
                    _check(f"dm {cell} {key} mean", vals.mean(), SS[cell][skey])
                mu = vals.mean()
                ax.errorbar(ci + off[ai], mu, yerr=[[mu - vals.min()], [vals.max() - mu]], fmt=MK.get(ck, "o"),
                            color=COL[ck], ms=4, capsize=1.5, lw=0.9, elinewidth=0.8)
        ax.axhline(0.0, color=COL["blind"], ls=":", lw=1.0)
        ax.set_xticks(range(len(cells)))
        ax.set_xticklabels(cells)
        ax.set_xlim(-0.6, len(cells) - 0.4)
        ax.set_xlabel(title)
        ax.grid(False)
    axes[0].axhline(DEC.D_ORACLE_MIN, ls="--", color=GREY, lw=0.8)
    axes[0].text(len(DEC.D_CELLS) - 0.45, DEC.D_ORACLE_MIN + 1.5, "D1: oracle ≥ 10 %", fontsize=6, color=GREY, ha="right")
    axes[0].set_ylim(-100, 30)
    axes[0].set_ylabel("share 100 (R_blind − R) / R_blind (%)")
    handles = [Line2D([], [], marker=MK[ck], ls="none", color=COL[ck], ms=4, label=lab) for _, lab, ck in arms]
    handles.append(Line2D([], [], ls=":", color=COL["blind"], lw=1.0, label="blind (reference, 0)"))
    handles.append(Line2D([], [], ls="--", color=GREY, lw=0.8, label="D1 threshold"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.27)
    _save(fig, out_dir, "fig7_dm_shares")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------- fig 8
def fig8_g2f_ceiling(out_dir):
    plt = _plt()
    from matplotlib.lines import Line2D
    S = json.load(open(os.path.join(V44, "summary.json")))
    V = json.load(open(os.path.join(V44, "verdict.json")))["criteria"]
    F = S["g2f"]["pair1"]["folds"]
    o = np.array([f["oracle_share"] for f in F])
    sr = np.array([f["sr_share"] for f in F])
    un = np.array([f["un_share"] for f in F])
    _check("G2F mean PI-UN minus SR", float(np.mean(un - sr)), V["G_mean_gain_vs_sr"], tol=1e-6)
    gain_line = DEC.G_MEAN_GAIN

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.0, 3.1), gridspec_kw=dict(width_ratios=[1, 1], wspace=0.3))
    axa.scatter(sr, o, marker=MK["oracle"], s=14, color=COL["oracle"], lw=0, label="privileged oracle")
    axa.scatter(sr, un, marker=MK["piun"], s=14, color=COL["piun"], lw=0, label="PI-UN (unknown noise, q = 1)")
    lo, hi = 40, 70
    xs = np.array([lo, hi])
    axa.plot(xs, xs, ls="--", color=GREY, lw=0.8, label="equal share")
    axa.plot(xs, xs + gain_line, ls=":", color=GREY, lw=1.0, label=f"+{gain_line:g} share points (registered)")
    axa.set_xlim(lo, hi)
    axa.set_ylim(lo, hi)
    axa.set_aspect("equal")
    axa.set_xlabel("shrunk-reuse share (%)")
    axa.set_ylabel("oracle or PI-UN share (%)")
    axa.grid(False)
    axa.legend(loc="upper left", frameon=False, handletextpad=0.3, borderaxespad=0.2)

    head_o = o - sr
    head_u = un - sr
    bins = np.arange(-8, 10 + 1, 1.0)
    axb.hist(head_o, bins=bins, histtype="step", color=COL["oracle"], lw=1.3, label="oracle − shrunk reuse")
    axb.hist(head_u, bins=bins, histtype="step", color=COL["piun"], lw=1.3, ls="--", label="PI-UN − shrunk reuse")
    axb.axvline(gain_line, ls=":", color=GREY, lw=1.0)
    axb.text(gain_line + 0.25, 0.4, f"+{gain_line:g} registered", fontsize=6, color=GREY, va="bottom")
    axb.set_ylim(0, 11)
    axb.set_xlabel("share difference (points), per fold")
    axb.set_ylabel("folds (of 25)")
    axb.legend(loc="upper left", frameon=False, handletextpad=0.4, borderaxespad=0.2, ncol=1)
    fig.subplots_adjust(bottom=0.16)
    _save(fig, out_dir, "fig8_g2f_ceiling")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
def figS_fast(out_dir, bench="strengthen/out_fast/bench_fastsdp.json"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with open(bench) as fh:
        B = json.load(fh)
    cells = [c for c in B["cells"] if not c["exact"]]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for noise, mk in (("known", "o"), ("unknown", "s")):
        cs = [c for c in cells if c["noise"] == noise]
        ax[0].loglog([c["n"] for c in cs], [c["median_generic"] for c in cs], mk, mfc="none", label=f"generic, {noise}")
        ax[0].loglog([c["n"] for c in cs], [c["median_fibre"] for c in cs], mk, label=f"fibre, {noise}")
    ax[0].set_xlabel("n = qd"); ax[0].set_ylabel("seconds per pair"); ax[0].legend(fontsize=7)
    sw = B["sweep"]
    ax[1].loglog([s["pairs"] for s in sw], [s["generic"] for s in sw], "o-", label="generic")
    ax[1].loglog([s["pairs"] for s in sw], [s["fibre"] for s in sw], "s-", label="fibre (incl. set-up)")
    ax[1].set_xlabel("query pairs"); ax[1].set_ylabel("total seconds"); ax[1].legend(fontsize=7)
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, "figS_fast.pdf"))


if __name__ == "__main__":
    which = sys.argv[1:] or ["fig5_finite_n", "fig6_coverage", "fig7_dm_shares", "fig8_g2f_ceiling", "figS_fast"]
    for w in which:
        globals()[w](OUT)
