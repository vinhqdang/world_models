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

# Okabe-Ito colour-blind-safe palette
BLUE, ORANGE, GREEN, VERM, SKY, PURPLE, YELLOW, BLACK, GREY = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#CC79A7", "#F0E442", "#000000", "#777777")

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
    ax.fill_between(l, lo, hi, color=SKY, alpha=0.45, lw=0, label="risk interval identified by factual data")
    ax.plot(l, truth, color=BLUE, label="risk in the true world (skew coordinate $+1$)")
    ax.plot([0], [r_lsym], "o", color=VERM, ms=5, label="minimax and regret rules (skew part 0)")
    ax.plot([0, 0], [lo[100], hi[100]], color=VERM, lw=0)
    rng = np.random.RandomState(0)
    xs = 1.18 + 0.07 * (rng.rand(len(restarts)) - 0.5)
    ax.plot(xs, restarts, "o", ms=2.2, mfc="none", mec=BLACK, mew=0.4, label="single restarts (60; skew part not recorded)")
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


def fig_cells():
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
    for ax, stats, title in [(axes[0], cell_stats_fresh(), "(a) fresh replicates"),
                             (axes[1], cell_stats_round1(), "(b) initial experiments, same four cells")]:
        x = np.arange(len(stats))
        for i, s in enumerate(stats):
            ax.plot([i, i], [s["rmin"], s["rmax"]], color=GREY, lw=2.4, solid_capstyle="butt", alpha=0.6,
                    label="single restarts, min to max (100 fits per cell)" if i == 0 else None)
            ax.plot(i - 0.22, s["rmean"], "_", color=GREY, ms=7, mew=1.2,
                    label="mean single restart" if i == 0 else None)
            ax.plot(i - 0.14, s["hh"], "s", color=ORANGE, ms=4, label="Hildreth-Houck predictor (best of four restarts)" if i == 0 else None)
            ax.plot(i - 0.05, s["sym"], "o", color=PURPLE, ms=5, label="symmetric rule" if i == 0 else None)
            ax.plot(i + 0.04, s["centre"], "o", color=BLUE, ms=4, mfc="none", mew=1.0, label="regret rule" if i == 0 else None)
            ax.plot(i + 0.13, s["minimax"], "^", color=VERM, ms=4.5, label="minimax rule" if i == 0 else None)
            ax.plot(i + 0.24, s["oracle"], "D", color=GREEN, ms=3.5, mfc="none", label="privileged kernel oracle" if i == 0 else None)
        ax.set_xticks(x)
        ax.set_xticklabels([s["label"] for s in stats])
        ax.set_title(title, fontsize=8, loc="left")
        ax.set_xlim(-0.6, len(stats) - 0.4)
    axes[0].set_ylabel("transport share (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01), handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.21, 1, 1))
    fig.savefig(os.path.join(OUT, "fig_cells.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------- Figure 3
def wilson(c, n, z=1.96):
    p = c / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


def fig_coverage():
    H = PI3["H1"]
    groups = [("GROT round 2 (G5)", "initial"), ("H3 (GROT_rep)", "fresh"), ("G3 units", "earlier"), ("all", "all units")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True)
    for ax, rule, title in [(axes[0], "pi_lsym", "(a) symmetric rule"), (axes[1], "pi_centre", "(b) regret rule"), (axes[2], "pi_minimax", "(c) minimax rule")]:
        for gi, (gk, gl) in enumerate(groups):
            for variant, col in [("unw", GREY), ("f1", BLUE)]:
                e = H[f"{rule}|{gk}|{variant}"]
                for kind, fill in [("strict", "none"), ("noise_aware", col)]:
                    c, n = e[kind]
                    p = c / n
                    lo, hi = wilson(c, n)
                    x = gi + (-0.16 if variant == "unw" else 0.16) + (-0.035 if kind == "strict" else 0.035)
                    ax.errorbar(x, p, yerr=[[p - lo], [hi - p]], fmt="o", ms=3.5, mfc=fill, mec=col, ecolor=col, elinewidth=0.5, capsize=0, mew=0.8)
        ax.axhline(0.95, color=BLACK, lw=0.4, ls="--")
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g[1] for g in groups], fontsize=6.5)
        ax.set_title(title, fontsize=8, loc="left")
        ax.set_ylim(0.5, 1.02)
    axes[0].set_ylabel("coverage of the 95% upper bound")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker="o", ls="", mfc="none", mec=GREY, label="no reweighting, strict"),
          Line2D([], [], marker="o", ls="", mfc=GREY, mec=GREY, label="no reweighting, noise-aware"),
          Line2D([], [], marker="o", ls="", mfc="none", mec=BLUE, label="context reweighting, strict"),
          Line2D([], [], marker="o", ls="", mfc=BLUE, mec=BLUE, label="context reweighting, noise-aware"),
          Line2D([], [], color=BLACK, ls="--", lw=0.4, label="nominal 0.95")]
    fig.legend(handles=hs, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01), handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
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
        ax.plot(e, bm, "o-", color=BLUE, ms=3, label="bound for the minimax rule")
        ax.plot(e, br, "s-", color=ORANGE, ms=3, label="bound for residual reuse")
        ax.axhline(pr["reuse_identified_risk"], color=GREY, lw=0.6, ls=":", label="identified risk of reuse (no misfit)")
        ax.axvline(breakdown(pr["curve"], pr["g_bar"], pr["reuse_identified_risk"]), color=VERM, lw=0.6, ls="--", label="breakdown value (reuse risk also lowered by $2\\varepsilon$)")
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
    fig_cells()
    fig_coverage()
    fig_basis()
