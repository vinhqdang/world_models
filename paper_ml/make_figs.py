"""Figures for the manuscript, generated from results/paper/PI.json and PI3.json.

Run from anywhere:  python3 paper_ml/make_figs.py
Writes PDF files to paper_ml/figs/.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "paper")
OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)

PI = json.load(open(os.path.join(RES, "PI.json")))
PI3 = json.load(open(os.path.join(RES, "PI3.json")))

# Okabe-Ito colour-blind-safe palette. One colour per rule, the same in every figure (also the TikZ figures,
# see figs/tikz/tikzpre.tex): reuse black, symmetric blue, regret green, minimax vermilion, HH and its restarts orange,
# privileged oracle grey, world A purple, world B sky.
BLUE, ORANGE, GREEN, VERM, SKY, PURPLE, YELLOW, BLACK, GREY = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#CC79A7", "#F0E442", "#222222", "#777777")
C_REUSE, C_SYM, C_REG, C_MIN, C_HH, C_OR = BLACK, BLUE, GREEN, VERM, ORANGE, GREY

plt.rcParams.update({
    "font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 0.9, "lines.markersize": 4,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 7,
    "pdf.fonttype": 42, "figure.dpi": 150,
})


# ---------------------------------------------------------------- Figure 1
def fig_interval():
    g = PI["G1"]["rotation_plusJ"]
    oracle = float(np.mean(g["measured_r2"]["oracle"]))
    r_lsym = g["population_pred_r2"]["pop_lsym"]       # R^2 of the symmetric rule = minimax = regret rule
    k = oracle - r_lsym                                 # loss coefficient in R^2 points per unit skew^2
    # world with skew coordinate delta (identified interval [-1, 1], true value +1);
    # rule = BLUP of a lift with skew coordinate l.  Thm 2: R2 = r_lsym - k l^2 + 2 k l delta
    l = np.linspace(-1.0, 1.0, 201)
    lo = r_lsym - k * l ** 2 - 2 * k * np.abs(l)
    hi = r_lsym - k * l ** 2 + 2 * k * np.abs(l)
    truth = r_lsym - k * l ** 2 + 2 * k * l * 1.0
    # consistency checks with the reported population values
    assert abs(truth[0] - g["population_pred_r2"]["pop_worst_lift"]) < 0.2, (truth[0], g["population_pred_r2"]["pop_worst_lift"])
    assert abs(truth[-1] - oracle) < 0.2
    restarts = np.array(g["restarts_r4"])

    fig, ax = plt.subplots(figsize=(4.8, 3.5))
    ax.fill_between(l, lo, hi, color=GREY, alpha=0.25, lw=0, label="risk interval identified by factual data")
    ax.plot(l, truth, color=BLACK, label="risk in the true world (skew coordinate $+1$)")
    ax.plot([0], [r_lsym], "o", color=C_SYM, ms=5, label="symmetric, regret and minimax rules (skew part 0)")
    ax.plot([0, 0], [lo[100], hi[100]], color=VERM, lw=0)
    rng = np.random.RandomState(0)
    xs = 1.18 + 0.07 * (rng.rand(len(restarts)) - 0.5)
    ax.plot(xs, restarts, "o", ms=2.2, mfc="none", mec=C_HH, mew=0.5, label="single restarts (60; skew part not recorded)")
    ax.axvline(1.0, color=GREY, lw=0.4, ls=":")
    ax.axvline(-1.0, color=GREY, lw=0.4, ls=":")
    ax.set_xlim(-1.08, 1.32)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel("skew coordinate of the lift (identified interval $[-1,1]$)")
    ax.set_ylabel("counterfactual $R^2$ (%)")
    ax.text(1.18, 108, "60\nrestarts", ha="center", va="bottom", fontsize=6.5)
    ax.set_ylim(-52, 125)
    h, lg = ax.get_legend_handles_labels()
    fig.legend(h, lg, loc="lower center", ncol=1, bbox_to_anchor=(0.5, -0.01), handlelength=1.4)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.savefig(os.path.join(OUT, "fig_interval.pdf"))
    plt.close(fig)
    return dict(oracle=oracle, r_lsym=r_lsym, k=k)


# ---------------------------------------------------------------- Figure 2
def cell_stats_fresh():
    out = []
    V6 = PI3["V"]["V6"]["cells"]
    for key, lab in [("GROT_E2o_rep", "Cup\nGR"), ("GROT_E2o_off_rep", "Cup\nGRO"),
                     ("GROT_E2o_weak_rep", "Cup\nGRO-w"), ("GROT_E1o_rep", "Hand\nGR")]:
        c = V6[key]
        out.append(dict(label=lab, sym=np.mean(c["pi_lsym"]), centre=np.mean(c["pi_centre"]), hh=np.mean(c["hh_binned_nug"]),
                        rmean=c["hh_single_pooled"]["mean"], rmin=c["hh_single_pooled"]["min"],
                        rmax=c["hh_single_pooled"]["max"], minimax=np.mean(c["pi_minimax"]),
                        oracle=np.mean(c["oracle_kernel_lm"]), centre_sd=np.std(c["pi_centre"], ddof=1),
                        hh_sd=np.std(c["hh_binned_nug"], ddof=1)))
    return out


def cell_stats_round1():
    out = []
    for key, lab in [("GROT_E2o", "Cup\nGR"), ("GROT_E2o_off", "Cup\nGRO"),
                     ("GROT_E2o_weak", "Cup\nGRO-w"), ("GROT_E1o", "Hand\nGR")]:
        c = PI["G5"]["cells"][key]
        a = c["arms"]
        res = np.array(c["hh_single_share"])        # seeds x restarts, share
        out.append(dict(label=lab, sym=np.mean(a["pi_lsym"]["share"]), centre=np.mean(a["pi_centre"]["share"]), hh=np.mean(a["hh_binned_nug"]["share"]),
                        rmean=res.mean(), rmin=res.min(), rmax=res.max(), minimax=np.mean(a["pi_minimax"]["share"]),
                        oracle=np.mean(a["oracle_kernel_lm"]["share"]),
                        centre_sd=np.std(a["pi_centre"]["share"], ddof=1), hh_sd=np.std(a["hh_binned_nug"]["share"], ddof=1)))
    return out


def wilson(c, n, z=1.96):
    p = c / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


def restart_shares():
    """Per-restart transport shares on the fresh cells, from raw/pi3_*_s*.json.

    The raw files hold losses. Transport share is affine in the loss, so it is calibrated per seed on two arms whose
    shares are in PI3.json (symmetric rule and HH); the third arm (regret) is reproduced exactly as a check."""
    out = {}
    V6 = PI3["V"]["V6"]["cells"]
    for key in V6:
        sh, sym = [], []
        for s in range(5):
            d = json.load(open(os.path.join(RES, "raw", "pi3_%s_s%d.json" % (key, s))))["losses"]
            k = list(d["pi_lsym"].keys())[0]
            m = lambda a: float(np.mean(d[a][k]))
            x1, x2 = m("pi_lsym"), m("hh_binned_nug")
            y1, y2 = V6[key]["pi_lsym"][s], V6[key]["hh_binned_nug"][s]
            B = (y2 - y1) / (x2 - x1)
            A = y1 - B * x1
            assert abs(A + B * m("pi_centre") - V6[key]["pi_centre"][s]) < 1e-6
            sh.append([A + B * m("hh_single_%d" % i) for i in range(1, 21)])
            sym.append(y1)
        sh = np.array(sh)
        assert abs(sh.min() - V6[key]["hh_single_pooled"]["min"]) < 1e-6 and abs(sh.max() - V6[key]["hh_single_pooled"]["max"]) < 1e-6
        out[key] = (sh, np.array(sym))
    return out


def fig_restarts():
    """Figure 2: the restart lottery on the fresh gain-rotation cells."""
    R = restart_shares()
    labs = [("GROT_E2o_rep", "Cup-GR"), ("GROT_E2o_off_rep", "Cup-GRO"), ("GROT_E2o_weak_rep", "Cup-GRO-w"), ("GROT_E1o_rep", "Hand-GR")]
    fig, ax = plt.subplots(figsize=(5.1, 2.7))
    rng = np.random.RandomState(1)
    for i, (k, lab) in enumerate(labs):
        sh, sym = R[k]
        allv = sh.ravel()
        ax.plot(i + 0.16 * (rng.rand(allv.size) - 0.5) - 0.12, allv, "o", ms=2.4, mfc="none", mec=C_HH, mew=0.45,
                label="single restarts of the classical predictor (5 seeds $\\times$ 20)" if i == 0 else None)
        ax.plot([i - 0.2, i - 0.04], [sh[0].min()] * 2, color=C_HH, lw=0.8)
        ax.plot([i - 0.2, i - 0.04], [sh[0].max()] * 2, color=C_HH, lw=0.8)
        ax.plot([i + 0.1, i + 0.34], [sym.mean()] * 2, color=C_SYM, lw=2.0, solid_capstyle="butt",
                label="symmetric rule (5 seeds, one line)" if i == 0 else None)
        ax.text(i + 0.22, sym.mean() + 2.0, "%.1f" % sym.mean(), color=C_SYM, fontsize=6.5, ha="center", va="bottom")
        spread = allv.max() - allv.min()
        ax.text(i - 0.12, allv.max() + 2.5, "%.0f" % spread, color=C_HH, fontsize=6.5, ha="center", va="bottom")
    ax.set_xticks(range(len(labs)))
    ax.set_xticklabels([l for _, l in labs])
    ax.set_ylabel("transport share (%)")
    ax.set_xlim(-0.55, len(labs) - 0.35)
    ax.set_ylim(5, 78)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=1, bbox_to_anchor=(0.5, -0.01), handletextpad=0.4)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(os.path.join(OUT, "fig_restarts.pdf"))
    plt.close(fig)
    return {lab: (R[k][0].min(), R[k][0].max(), R[k][1].mean()) for k, lab in labs}


def _legend_cells():
    from matplotlib.lines import Line2D
    return [Line2D([], [], color=C_HH, lw=2.4, alpha=0.35, label="single restarts, min to max"),
            Line2D([], [], color=C_HH, marker="_", ls="", ms=7, mew=1.3, label="mean single restart"),
            Line2D([], [], color=C_HH, marker="s", ls="", ms=3.6, label="Hildreth-Houck predictor"),
            Line2D([], [], color=C_SYM, marker="o", ls="", ms=4.6, label="symmetric rule"),
            Line2D([], [], color=C_REG, marker="o", ls="", ms=4, mfc="none", mew=1.0, label="regret rule"),
            Line2D([], [], color=C_MIN, marker="^", ls="", ms=4.2, label="minimax rule"),
            Line2D([], [], color=C_OR, marker="D", ls="", ms=3.3, mfc="none", label="privileged kernel oracle")]


def fig_results():
    """Figure 8: per-cell results on the four gain-rotation cells (fresh replicates and initial study)."""
    fig, axt = plt.subplots(1, 2, figsize=(5.2, 2.75), sharey=True)
    for ax, stats, title in [(axt[0], cell_stats_fresh(), "(a) fresh replicates"),
                             (axt[1], cell_stats_round1(), "(b) initial study, same cells")]:
        for i, s in enumerate(stats):
            ax.plot([i, i], [s["rmin"], s["rmax"]], color=C_HH, lw=2.4, solid_capstyle="butt", alpha=0.35)
            ax.plot(i - 0.22, s["rmean"], "_", color=C_HH, ms=7, mew=1.3)
            ax.plot(i - 0.14, s["hh"], "s", color=C_HH, ms=3.6)
            ax.plot(i - 0.05, s["sym"], "o", color=C_SYM, ms=4.6)
            ax.plot(i + 0.04, s["centre"], "o", color=C_REG, ms=4, mfc="none", mew=1.0)
            ax.plot(i + 0.13, s["minimax"], "^", color=C_MIN, ms=4.2)
            ax.plot(i + 0.24, s["oracle"], "D", color=C_OR, ms=3.3, mfc="none")
        ax.set_xticks(range(len(stats)))
        ax.set_xticklabels([x["label"] for x in stats], fontsize=6.5)
        ax.set_title(title, fontsize=8, loc="left")
        ax.set_xlim(-0.6, len(stats) - 0.4)
        ax.set_ylim(10, 72)
    axt[0].set_ylabel("transport share (%)")
    fig.legend(handles=_legend_cells(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01), handletextpad=0.3,
               columnspacing=1.0, fontsize=6.3)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(os.path.join(OUT, "fig_results.pdf"))
    plt.close(fig)


def fig_coverage():
    """Supplementary figure: coverage of the 95% upper bounds with Wilson intervals."""
    from matplotlib.lines import Line2D
    H = PI3["H1"]
    groups = [("GROT round 2 (G5)", "initial"), ("H3 (GROT_rep)", "fresh"), ("G3 units", "earlier"), ("all", "all")]
    fig, axc = plt.subplots(1, 3, figsize=(5.4, 2.5), sharey=True)
    for ax, rule, col, title in [(axc[0], "pi_lsym", C_SYM, "(a) symmetric"), (axc[1], "pi_centre", C_REG, "(b) regret"), (axc[2], "pi_minimax", C_MIN, "(c) minimax")]:
        for gi, (gk, gl) in enumerate(groups):
            for variant, mk in [("unw", "s"), ("f1", "o")]:
                e = H["%s|%s|%s" % (rule, gk, variant)]
                for kind, filled in [("strict", False), ("noise_aware", True)]:
                    c, n = e[kind]
                    p = c / n
                    lo, hi = wilson(c, n)
                    x = gi + (-0.17 if variant == "unw" else 0.17) + (-0.04 if kind == "strict" else 0.04)
                    ax.errorbar(x, p, yerr=[[p - lo], [hi - p]], fmt=mk, ms=3.2, mfc=col if filled else "white", mec=col, ecolor=col,
                                elinewidth=0.5, capsize=0, mew=0.8)
        ax.axhline(0.95, color=BLACK, lw=0.4, ls="--")
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g[1] for g in groups], fontsize=6)
        ax.set_title(title, fontsize=8, loc="left")
        ax.set_ylim(0.5, 1.02)
    axc[0].set_ylabel("coverage of the 95% bound")
    hc = [Line2D([], [], marker="o", ls="", mfc="0.3", mec="0.3", ms=3.2, label="reweighted"),
          Line2D([], [], marker="s", ls="", mfc="0.3", mec="0.3", ms=3.2, label="not reweighted"),
          Line2D([], [], marker="o", ls="", mfc="0.3", mec="0.3", ms=3.2, label="noise-aware (filled)"),
          Line2D([], [], marker="o", ls="", mfc="white", mec="0.3", ms=3.2, label="strict (open)"),
          Line2D([], [], color=BLACK, ls="--", lw=0.4, label="nominal 0.95")]
    fig.legend(handles=hc, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01), handletextpad=0.3, columnspacing=1.0, fontsize=6.3)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(OUT, "fig_coverage.pdf"))
    plt.close(fig)


def breakdown(curve, g_bar, r_reuse):
    xs = [c["eps_over_gbar"] for c in curve]
    f = [np.sqrt(c["B_pi_minimax"]) + 2 * c["eps_over_gbar"] * g_bar for c in curve]
    target = np.sqrt(r_reuse)
    for i in range(1, len(xs)):
        if f[i] >= target:
            return xs[i - 1] + (target - f[i - 1]) / (f[i] - f[i - 1]) * (xs[i] - xs[i - 1])
    return float("nan")


# ---------------------------------------------------------------- Figure 4
def fig_basis():
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8))
    for ax, key, title in [(axes[0], "hand_affine100", "(a) hand-reach gain cell"),
                           (axes[1], "E1_nu50_gain_iid100", "(b) hand-reach gain cell, amplitude 0.5")]:
        pr = PI["G4"][key]["prop9"]
        eps = np.array([c["eps_over_gbar"] for c in pr["curve"]])
        bm = np.array([c["B_pi_minimax"] for c in pr["curve"]])
        br = np.array([c["B_reuse"] for c in pr["curve"]])
        e = np.where(eps == 0, 0.002, eps)
        ax.plot(e, bm, "o-", color=C_MIN, ms=3, label="bound for the minimax rule")
        ax.plot(e, br, "s-", color=C_REUSE, ms=3, label="bound for residual reuse")
        ax.axhline(pr["reuse_identified_risk"], color=GREY, lw=0.6, ls=":", label="identified risk of reuse (no misfit)")
        ax.axvline(breakdown(pr["curve"], pr["g_bar"], pr["reuse_identified_risk"]), color=GREY, lw=0.8, ls="--", label="breakdown value (reuse risk also lowered by $2\\varepsilon$)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("misspecification size $\\varepsilon/\\bar g$ (leftmost point: $\\varepsilon=0$)")
        ax.set_title(title, fontsize=8, loc="left")
    axes[0].set_ylabel("upper bound on the risk")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01), handletextpad=0.4, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.savefig(os.path.join(OUT, "fig_basis.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    info = fig_interval()
    print("fig1", info)
    for nm, f in [("fresh", cell_stats_fresh), ("round1", cell_stats_round1)]:
        for s in f():
            print(nm, s["label"].replace("\n", " "), {k: round(float(v), 2) for k, v in s.items() if k != "label"})
    print("fig2 (seed 0 min, max; symmetric mean)", {k: tuple(round(float(x), 2) for x in v) for k, v in fig_restarts().items()})
    fig_results()
    fig_coverage()
    fig_basis()
