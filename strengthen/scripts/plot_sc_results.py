"""Result figures of paper_sc/main.tex (Figs. 5-8 and the exploratory speed-up figure).

Every confirmatory figure reads the finished v4.4 outputs (strengthen/out_v44/ merged summaries) and the per-unit JSON files of
strengthen/out_v42/ (read-only). Thresholds are imported from strengthen/scripts/decide_v4_4.py, never typed in here. Each
function asserts that the per-unit files reproduce the merged summary numbers it plots, so a mismatch stops the run.

Figures (PDF in paper_sc/figs/results/, plus a 150-dpi PNG with the same stem for checking):
  fig5_finite_n      identified-risk relative error of NL3b (linear basis, 5 seeds 10-14) at n = 20 000, 80 000, 320 000 on
                     log-log axes: seed mean with 95 % seed-bootstrap interval and the individual seeds. NL3-poly2 (the A1-failing
                     poly2 basis on the NL3 world) at n = 20 000 only, because the n-sweep was run for NL3b alone. Each threshold is
                     drawn only at the sample size where its criterion is evaluated: N1_n (3 %) and N4_n (5 %) at n = 20 000,
                     the N1_noise_not_bias population tolerance (1.0 %) at n = 320 000. The population checks (N1_pop, N4_pop)
                     compare a bias against an independent Monte Carlo truth and do not depend on n, so they are not drawn.
  fig6_coverage      left: coverage of the betting bound (filled) and of the asymptotic CLT bound (open) for the four non-trivial
                     rules (L_id, centre, minimax, zero-skew) on the 40 gain-rotation units; L_id by n (worst of the three
                     in-model worlds) and for the misspecified world; dm_control at n_C = 4 000 per rule (four cells pooled,
                     20 units per rule) plus the nonlinear R-NL cell. Dashed line at the nominal 0.95; exceedance counts printed
                     beside each row. Right: median ratio of the bound to the measured risk on the same rows (log scale), with
                     the vacuity guard C_VAC = 3 as a dashed line.
  fig7_dm_shares     dm_control shares 100 (R_blind - R) / R_blind per cell (R-MD, R-GO, F-MD, F-GO left; R-NL right) for the
                     arms oracle, L_id, minimax, zero-skew, HH single, HH best of 4 and reuse, mean over seeds 0-4 with the seed
                     range; the blind arm is the zero reference line. Dashed line at the oracle-share threshold (10 %,
                     D_ORACLE_MIN) on the left panel, named in the legend.
  fig8_g2f_ceiling   G2F primary design (pair 1, 25 folds). Left: per fold, the privileged-oracle share and the PI-UN share
                     against the shrunk-reuse share, with the diagonal and the registered +2 share-point line. Right: histograms
                     over folds of oracle minus shrunk reuse and PI-UN minus shrunk reuse, with the +2 line.
  fig9_ratio_n       median ratio of bound to measured risk (UCB / measured) against sample size, L_id, log-log. (a) synthetic
                     in-model worlds (gauss, uniform, t3clip), n = 200..20 000, median and min-max over worlds. (b) dm_control,
                     the four identification cells pooled (20 units), n_C = 500..4 000, median and min-max over units. Base
                     BET and asymptotic CLT for both; the range-penalised betting variant (cert L_id 'i3') only at n_C = 4 000,
                     the only size it is stored at. Dashed line at ratio 1, dotted line at the vacuity guard C_VAC.
  figS_fast          exploratory: (a) main design and (b) full-rank design (post hoc): median time per pair by n-bar (log-log),
                     generic programs, conic fibre path and matrix-free path, median over the cells of each n-bar (reads
                     strengthen/out_fast/bench_fastsdp.json and strengthen/out_fast_fullrank/bench_fastsdp.partial.json);
                     (c) total time against the number of query pairs, n-bar = 16 (solid) and 32 (dashed).

Arm names and colours: one map, ARM, used by every figure. "reuse" (dm_control, Fig. 7) and "shrunk reuse" (G2F, Fig. 8) are
the same arm at known N = 0 (calibrated shrinkage equals reuse) and are kept as two labels with two colours only because they are
reported under two names in the text.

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

# ----------------------------------------------------------------------------------------------------------------------
# one arm -> (label in manuscript notation, colour, marker) map, used by every figure
# ----------------------------------------------------------------------------------------------------------------------
ARM = {
    "oracle":       ("oracle", "#0072B2", "o"),
    "L_id":         (r"$L_{\mathrm{id}}$", "#E69F00", "s"),
    "centre":       ("centre", "#009E73", "o"),
    "minimax":      ("minimax", "#D55E00", "D"),
    "zero-skew":    ("zero-skew", "#7B3294", "h"),
    "HH single":    ("HH single", "#332288", "^"),
    "HH best of 4": ("HH best of 4", "#CC6677", "P"),
    "reuse":        ("reuse", "#882255", "v"),
    "shrunk reuse": ("shrunk reuse", "#44AA99", "<"),
    "blind":        ("blind", "#8C564B", "x"),
    "PI-UN":        ("PI-UN", "#000000", "^"),
}
GREY = "0.45"


def _lab(arm):
    return ARM[arm][0]


def _col(arm):
    return ARM[arm][1]


def _mk(arm):
    return ARM[arm][2]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.2, "lines.markersize": 4,
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                         "mathtext.default": "regular"})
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
    from matplotlib.lines import Line2D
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
    # tolerance of N1_noise_not_bias at n = 320 000 (decide_v4_4.criteria); the population check tolerances are not drawn
    tol_320k = DEC.pop_tol(w1s["nl3b_se_320k"])

    fig, ax = plt.subplots(figsize=(3.4, 3.7))
    c_lid = _col("L_id")
    for s_i in range(len(seeds)):
        ax.plot(x, E[s_i] * 100, ls="none", marker="o", ms=2, color=c_lid, alpha=0.35)
    ax.errorbar(x, m * 100, yerr=[(m - ci[:, 0]) * 100, (ci[:, 1] - m) * 100], color=c_lid, marker=_mk("L_id"), ms=4,
                capsize=2, lw=1.2)
    ax.errorbar([20000.0], [mp * 100], yerr=[[(mp - cip[0]) * 100], [(cip[1] - mp) * 100]], color="0.15", marker="D",
                ms=3.5, capsize=2, lw=1.0, ls="none")
    for xi, mi in zip(x, m):
        ax.annotate(f"{mi * 100:.1f} %", (xi, mi * 100), textcoords="offset points", xytext=(5, -2), fontsize=6.5)
    # below the point: above it the label would sit on the 3 % threshold line
    ax.annotate(f"{mp * 100:.1f} %", (20000.0, mp * 100), textcoords="offset points", xytext=(-6, -7), fontsize=6.5,
                ha="right", va="top", color="0.15")

    # thresholds, each drawn only at the sample size where its criterion is evaluated
    half = 1.22
    x0, x2 = x[0], x[-1]
    ax.hlines(DEC.W1_N_TOL * 100, x0 / half, x0 * half, ls="--", color="0.2", lw=1.1)
    ax.hlines(DEC.W1_GEN_N_TOL * 100, x0 / half, x0 * half, ls="-.", color="0.2", lw=1.1)
    ax.hlines(tol_320k * 100, x2 / half, x2 * half, ls=":", color="0.2", lw=1.4)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([20000, 80000, 320000])
    ax.set_xticklabels(["2×10⁴", "8×10⁴", "3.2×10⁵"])
    ax.minorticks_off()
    ax.set_yticks([1, 2, 3, 5, 10, 20, 50])
    ax.set_yticklabels(["1", "2", "3", "5", "10", "20", "50"])
    ax.set_ylim(0.8, 60)
    ax.set_xlim(13000, 500000)
    ax.set_xlabel("sample size n (log scale)")
    ax.set_ylabel("identified-risk relative error (%)")
    ax.grid(False)
    handles = [Line2D([], [], ls="none", marker="o", ms=2, color=c_lid, alpha=0.5),
               Line2D([], [], ls="none", marker=_mk("L_id"), color=c_lid, ms=4),
               Line2D([], [], ls="none", marker="D", color="0.15", ms=3.5),
               Line2D([], [], ls="--", color="0.2", lw=1.1),
               Line2D([], [], ls="-.", color="0.2", lw=1.1),
               Line2D([], [], ls=":", color="0.2", lw=1.4)]
    labels = ["NL3b, linear basis: individual seeds",
              "NL3b, linear basis: mean, 95 % seed bootstrap",
              "NL3, quadratic basis (A1 fails), n = 2×10⁴: mean, 95 % bootstrap",
              f"{DEC.W1_N_TOL * 100:g} % threshold (linear basis)",
              f"{DEC.W1_GEN_N_TOL * 100:g} % threshold (quadratic basis, A1 fails)",
              f"tolerance at n = 3.2×10⁵: {tol_320k * 100:.1f} %"]
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, handletextpad=0.5,
              borderaxespad=0.0, fontsize=6.2, ncol=1)
    fig.tight_layout()
    _save(fig, out_dir, "fig5_finite_n")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------- fig 6
def _fig6_rows():
    """Rows of fig 6: dicts with coverage (BET, CLT), median bound/risk ratio (BET, CLT), exceedance count."""
    rows = []

    def add(group, label, arm, bet, clt, rb, rc, exc, n):
        rows.append(dict(group=group, label=label, arm=arm, bet=bet, clt=clt, rb=rb, rc=rc, exc=exc, n=n))

    # gain-rotation units (GROT): 8 cells x 5 fit seeds; rules are the non-trivial arms of the summary
    G = _jl(os.path.join(V42, "grot", "*.json"))
    S3 = json.load(open(os.path.join(V44, "summary_w3x.json")))["summary"]
    for key, arm in (("pi_lsym", "L_id"), ("pi_centre", "centre"), ("pi_minimax", "minimax"), ("zc", "zero-skew")):
        es = [r["rules"][key] for r in G if key in r["rules"]]
        bet = np.mean([e["ucb"]["BET"] >= e["measured"] for e in es])
        clt = np.mean([e["ucb"]["CLT"] >= e["measured"] for e in es])
        rb = np.median([e["ucb"]["BET"] / e["measured"] for e in es])
        rc = np.median([e["ucb"]["CLT"] / e["measured"] for e in es])
        exc = int(sum(e["g_exceed"] for e in es))
        if key in S3["median_ratio_nt"]:
            _check(f"GROT median ratio BET {key}", rb, S3["median_ratio_nt"][key])
        add("GROT", _lab(arm), arm, bet, clt, rb, rc, exc, len(es))
    # synthetic worlds (L_id): in-model worst over gauss / uniform / t3clip; misspecified world
    W3 = {}
    for f in glob.glob(os.path.join(V42, "w3s", "*.json")):
        d = json.load(open(f))
        W3[(d["L_id"]["world"], d["L_id"]["n"])] = d["L_id"]
    for n in (200, 1000, 5000, 20000):
        inm = [W3[(w, n)] for w in ("gauss", "uniform", "t3clip")]
        add("synthetic", f"n = {n:,}", "L_id",
            min(v["coverage"]["BET"] for v in inm), min(v["coverage"]["CLT"] for v in inm),
            float(np.median([v["ratio_median"]["BET"] for v in inm])),
            float(np.median([v["ratio_median"]["CLT"] for v in inm])),
            int(sum(v["g_exceed_reps"] for v in inm)), 3 * 1000)
    for n in (200, 1000, 5000, 20000):
        v = W3[("misspec", n)]
        add("misspec", f"n = {n:,}", "L_id", v["coverage"]["BET"], v["coverage"]["CLT"],
            v["ratio_median"]["BET"], v["ratio_median"]["CLT"], int(v["g_exceed_reps"]), 1000)
    # dm_control certificate at n_C = 4000, one row per rule: four pooled cells (20 units per rule) and the nonlinear R-NL cell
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

    for rule, arm in (("L_id", "L_id"), ("centre", "centre"), ("minimax", "minimax"), ("zc", "zero-skew")):
        bet, clt, rb, rc, exc, n = dm_rule(rule, DEC.D_CELLS)
        if rule == "L_id":
            _check("dm median ratio L_id n_C=4000", rb, S3d["L_id"])
        add("dm", f"dm_control, n_C = 4 000: {_lab(arm)}", arm, bet, clt, rb, rc, exc, n)
    bet, clt, rb, rc, exc, n = dm_rule("L_id", ("R-NL",))
    add("dm", f"dm_control, n_C = 4 000: {_lab('L_id')}, R-NL cell", "L_id", bet, clt, rb, rc, exc, n)
    return rows


def fig6_coverage(out_dir):
    plt = _plt()
    from matplotlib.lines import Line2D
    rows = _fig6_rows()
    headers = {"GROT": "gain-rotation cells (40 units per rule)", "synthetic": "synthetic in-model, $L_{\\mathrm{id}}$ (worst of 3)",
               "misspec": "misspecified world, $L_{\\mathrm{id}}$"}
    ypos, labels, ylab_bold = [], [], []
    y = 0.0
    last = None
    for r in rows:
        if r["group"] != last:
            if last is not None:
                y -= 0.5
            if r["group"] in headers:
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

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.0, 4.6), sharey=True, gridspec_kw=dict(wspace=0.08))
    # the two bound types sit at +/- OFF row units so that they do not hide each other when they coincide (e.g. both at
    # coverage 0); the betting marker is drawn last (zorder) so a coinciding asymptotic marker cannot cover it
    OFF = 0.15
    for r in rows:
        c = _col(r["arm"])
        y_bet, y_clt = r["y"] + OFF, r["y"] - OFF
        axa.plot([r["clt"]], [y_clt], marker="o", ms=4.0, mfc="white", mec=c, ls="none", mew=1.0, zorder=2)
        axa.plot([r["bet"]], [y_bet], marker="o", ms=4.0, color=c, ls="none", zorder=3)
        axa.text(1.06, r["y"], f"exc {r['exc']}", fontsize=6.5, va="center", ha="left", color="0.25")
        if r["rc"] > 0:
            axb.plot([r["rc"]], [y_clt], marker="o", ms=4.0, mfc="white", mec=c, ls="none", mew=1.0, zorder=2)
        if r["rb"] > 0:
            axb.plot([r["rb"]], [y_bet], marker="o", ms=4.0, color=c, ls="none", zorder=3)
        if r["rb"] <= 0 or r["rc"] <= 0:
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
    handles = [Line2D([], [], marker="o", ls="none", color="0.1", ms=4.5, label="betting bound (BET)"),
               Line2D([], [], marker="o", ls="none", mfc="white", mec="0.1", ms=4.5, mew=1.0,
                      label="asymptotic bound (CLT)"),
               Line2D([], [], ls="--", color=GREY, lw=0.8, label="nominal 0.95 (left) / vacuity guard (right)"),
               Line2D([], [], marker="x", ls="none", color="0.3", ms=3.5, mew=0.8,
                      label="median ratio ≤ 0 (marked ×, value not drawn)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.subplots_adjust(bottom=0.2)
    _save(fig, out_dir, "fig6_coverage")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------- fig 9
BOUND_COL = {"BET": "#0072B2", "BET-R": "#CC79A7", "CLT": "#009E73"}   # bound types; not arm colours


def _ratio_band(M):
    """Median over the last axis (units or worlds) with min-max band; M has shape (n_values, k). Non-positive ratios
    (an asymptotic UCB below zero) are kept in the band; the median must be positive for the log axis."""
    M = np.asarray(M, float)
    med = np.median(M, axis=1)
    if not (med > 0).all():
        raise AssertionError("median ratio <= 0 on a log axis")
    return med, M.min(axis=1), M.max(axis=1), int((M <= 0).sum())


def fig9_ratio_n(out_dir):
    """Median ratio UCB / measured risk against sample size, L_id only (a: synthetic in-model; b: dm_control)."""
    plt = _plt()
    from matplotlib.lines import Line2D
    # (a) synthetic in-model worlds, L_id: per-world median ratio over reps (w3s ratio_median), median and min-max over worlds
    ns_syn = [200, 1000, 5000, 20000]
    W3 = {}
    for f in glob.glob(os.path.join(V42, "w3s", "*.json")):
        d = json.load(open(f))
        W3[(d["L_id"]["world"], d["L_id"]["n"])] = d["L_id"]
    worlds = ("gauss", "uniform", "t3clip")
    syn = {b: _ratio_band([[W3[(w, n)]["ratio_median"][b] for w in worlds] for n in ns_syn]) for b in ("BET", "CLT")}
    print("fig9 (a) non-positive per-world ratios:", {b: syn[b][3] for b in syn})
    S3 = json.load(open(os.path.join(V44, "summary_w3x.json")))["summary"]
    
    # (b) dm_control, L_id, four identification cells pooled: ratio per unit (by_n[n_C][bound] / measured)
    ncs = [500, 1000, 2000, 4000]
    D = [r for r in _jl(os.path.join(V42, "dm", "*.json")) if r["cell"] in DEC.D_CELLS]
    assert len(D) == 4 * 5, f"expected 20 identification units, found {len(D)}"
    dm = {b: _ratio_band([[r["cert"]["L_id"]["by_n"][str(n)][b] / r["cert"]["L_id"]["measured"] for r in D] for n in ncs])
          for b in ("BET", "CLT")}
    print("fig9 (b) non-positive per-unit ratios (n_C 500..4000):", {b: [dm[b][3]] for b in dm})
    _check("dm median ratio BET L_id n_C=4000", dm["BET"][0][-1], S3["median_ratio_dm"]["L_id"])
    # range-penalised variant (cert L_id 'i3'): stored only once, at n_C = NC = 4000 (w42_dm.py), so one point
    bad = [r["seed"] for r in D if "bet" not in r["cert"]["L_id"]["i3"]]
    assert not bad, f"variant failed on units {bad}"
    iv = np.array([r["cert"]["L_id"]["i3"]["bet"] / r["cert"]["L_id"]["measured"] for r in D])
    var = (np.median(iv), iv.min(), iv.max())
    print("fig9 variant non-positive:", int((iv <= 0).sum()))

    print("fig9 (a) synthetic L_id, n:", ns_syn)
    for b in ("BET", "CLT"):
        print(f"  {b} median {np.round(syn[b][0], 3).tolist()} min {np.round(syn[b][1], 3).tolist()} max {np.round(syn[b][2], 3).tolist()}")
    print("fig9 (b) dm_control L_id, n_C:", ncs)
    for b in ("BET", "CLT"):
        print(f"  {b} median {np.round(dm[b][0], 3).tolist()} min {np.round(dm[b][1], 3).tolist()} max {np.round(dm[b][2], 3).tolist()}")
    print(f"  BET-R (n_C=4000 only) median {var[0]:.3f} min {var[1]:.3f} max {var[2]:.3f}")

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True, gridspec_kw=dict(wspace=0.1))
    ylim = (0.3, 60.0)
    for ax, (x, data, title) in ((axa, (np.array(ns_syn, float), syn, "(a) synthetic in-model, $L_{\\mathrm{id}}$")),
                                 (axb, (np.array(ncs, float), dm, "(b) dm_control, $L_{\\mathrm{id}}$, four cells"))):
        for b in ("BET", "CLT"):
            med, lo, hi = data[b][:3]
            lo = np.maximum(lo, ylim[0])          # a band below the axis floor is drawn at the floor
            ax.fill_between(x, lo, hi, color=BOUND_COL[b], alpha=0.18, lw=0)
            ax.plot(x, med, marker="o", ms=3.5, color=BOUND_COL[b], lw=1.2)
        ax.axhline(1.0, ls="--", color=GREY, lw=0.8)
        ax.axhline(DEC.C_VAC, ls=":", color=GREY, lw=0.9)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.minorticks_off()
        ax.set_ylim(*ylim)
        ax.set_title(title, loc="left", fontsize=8)
        ax.set_xlabel("sample size $n$ (log scale)" if ax is axa else "calibration size $n_C$ (log scale)")
    axa.set_xlim(150, 30000)
    axa.set_xticks([200, 1000, 5000, 20000])
    axa.set_xticklabels(["200", "1 000", "5 000", "20 000"])
    axb.set_xlim(400, 5500)
    axb.set_xticks(ncs)
    axb.set_xticklabels(["500", "1 000", "2 000", "4 000"])
    yt = [0.5, 1, 2, 3, 5, 10, 20, 50]
    axa.set_yticks(yt)
    axa.set_yticklabels([f"{t:g}" for t in yt])
    axa.set_ylabel("median UCB / measured risk")
    # the variant: one point at n_C = 4000, offset slightly to the right so it does not sit on the base marker
    xv = 4000 * 1.12
    med, lo, hi = var
    axb.errorbar([xv], [med], yerr=[[med - lo], [hi - med]], fmt="D", ms=3.5, color=BOUND_COL["BET-R"], capsize=2,
                 lw=1.0, zorder=4)
    handles = [Line2D([], [], color=BOUND_COL["BET"], marker="o", ms=3.5, lw=1.2, label="betting bound (BET)"),
               Line2D([], [], color=BOUND_COL["BET-R"], marker="D", ms=3.5, ls="none",
                      label="BET, range-penalised variant (only at $n_C$ = 4 000)"),
               Line2D([], [], color=BOUND_COL["CLT"], marker="o", ms=3.5, lw=1.2, label="asymptotic bound (CLT)"),
               Line2D([], [], color=GREY, ls="--", lw=0.8, label="ratio 1: bound = measured risk"),
               Line2D([], [], color=GREY, ls=":", lw=0.9, label=f"vacuity guard $C_{{\\mathrm{{VAC}}}}$ = {DEC.C_VAC:g}")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02), fontsize=6.5,
               columnspacing=1.2, handlelength=2.2)
    fig.subplots_adjust(bottom=0.36, left=0.09, right=0.98, top=0.9)
    _save(fig, out_dir, "fig9_ratio_n")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------- fig 7
def fig7_dm_shares(out_dir):
    plt = _plt()
    from matplotlib.lines import Line2D
    U = {(r["cell"], r["seed"]): r for r in _jl(os.path.join(V42, "dm", "*.json"))}
    seeds = [0, 1, 2, 3, 4]
    SUM = json.load(open(os.path.join(V44, "summary.json")))["sim"]
    SS = dict(SUM["cells"])
    SS["R-NL"] = SUM["nl_cell"]
    # (key in the per-unit share dict, arm name in ARM); "zc" is the zero-skew completion, "minimax" the minimax rule
    arms = [("oracle", "oracle"), ("L_id", "L_id"), ("minimax", "minimax"), ("zc", "zero-skew"),
            ("hh_single", "HH single"), ("hh_best4", "HH best of 4"), ("reuse", "reuse")]
    cell_sets = [(DEC.D_CELLS, "identification cells (R-MD, R-GO, F-MD, F-GO)"), (("R-NL",), "nonlinear cell (R-NL)")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.7), sharey=True, gridspec_kw=dict(width_ratios=[4, 1], wspace=0.08))
    off = np.linspace(-0.36, 0.36, len(arms))
    for ax, (cells, title) in zip(axes, cell_sets):
        for ci, cell in enumerate(cells):
            for ai, (key, arm) in enumerate(arms):
                vals = np.array([U[(cell, s)]["share"][key] for s in seeds])
                if key in ("oracle", "L_id", "reuse"):
                    skey = {"oracle": "oracle_share", "L_id": "lid_share", "reuse": "reuse_share"}[key]
                    _check(f"dm {cell} {key} mean", vals.mean(), SS[cell][skey])
                mu = vals.mean()
                ax.errorbar(ci + off[ai], mu, yerr=[[mu - vals.min()], [vals.max() - mu]], fmt=_mk(arm),
                            color=_col(arm), ms=4, capsize=1.5, lw=0.9, elinewidth=0.8)
        ax.axhline(0.0, color=_col("blind"), ls=":", lw=1.0)
        ax.set_xticks(range(len(cells)))
        ax.set_xticklabels(cells)
        ax.set_xlim(-0.6, len(cells) - 0.4)
        ax.set_xlabel(title)
        ax.grid(False)
    axes[0].axhline(DEC.D_ORACLE_MIN, ls="--", color=GREY, lw=0.8)
    axes[0].set_ylim(-100, 30)
    axes[0].set_ylabel("share relative to blind (%)")
    # the threshold is named in the legend, not on the line: a label on the line overprints the R-MD / R-GO markers
    handles = [Line2D([], [], marker=_mk(arm), ls="none", color=_col(arm), ms=4, label=_lab(arm)) for _, arm in arms]
    handles.append(Line2D([], [], ls=":", color=_col("blind"), lw=1.0, label="blind (reference, share 0)"))
    handles.append(Line2D([], [], ls="--", color=GREY, lw=0.8,
                          label=f"oracle share {DEC.D_ORACLE_MIN:g} % (pre-registered level)"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.28)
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

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.0, 3.3), gridspec_kw=dict(width_ratios=[1, 1], wspace=0.32))
    axa.scatter(sr, o, marker=_mk("oracle"), s=14, color=_col("oracle"), lw=0, label=_lab("oracle"))
    axa.scatter(sr, un, marker=_mk("PI-UN"), s=14, color=_col("PI-UN"), lw=0, label=_lab("PI-UN"))
    lo, hi = 40, 70
    xs = np.array([lo, hi])
    axa.plot(xs, xs, ls="--", color=GREY, lw=0.8, label="equal share")
    axa.plot(xs, xs + gain_line, ls=":", color=GREY, lw=1.0, label=f"+{gain_line:g} share points (registered)")
    axa.set_xlim(lo, hi)
    axa.set_ylim(lo, hi)
    axa.set_aspect("equal")
    axa.set_xlabel(f"{_lab('shrunk reuse')} share (%)")
    axa.set_ylabel("oracle or PI-UN share (%)")
    axa.grid(False)
    axa.legend(loc="lower right", frameon=False, handletextpad=0.3, borderaxespad=0.2)

    head_o = o - sr
    head_u = un - sr
    b_lo = int(np.floor(min(head_o.min(), head_u.min()))) - 1
    b_hi = int(np.ceil(max(head_o.max(), head_u.max()))) + 1
    bins = np.arange(b_lo, b_hi + 1, 1.0)
    axb.hist(head_o, bins=bins, histtype="step", color=_col("oracle"), lw=1.3, label="oracle minus shrunk reuse")
    axb.hist(head_u, bins=bins, histtype="step", color=_col("PI-UN"), lw=1.3, ls="--",
             label="PI-UN minus shrunk reuse")
    axb.axvline(gain_line, ls=":", color=GREY, lw=1.0)
    axb.set_xlim(b_lo, b_hi)
    axb.set_ylim(0, 14)
    axb.set_xlabel("share difference (points), per fold")
    axb.set_ylabel("folds (of 25)")
    axb.text(gain_line + 0.3, 13.6, f"+{gain_line:g} registered", fontsize=6, color=GREY, va="top", ha="left")
    axb.legend(loc="upper left", frameon=False, handletextpad=0.4, borderaxespad=0.2, ncol=1,
               bbox_to_anchor=(0.0, 0.9))
    fig.subplots_adjust(bottom=0.17)
    _save(fig, out_dir, "fig8_g2f_ceiling")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
# solver paths of figS_fast: one colour (Okabe-Ito) and one marker per path, the same in every panel
FAST_PATHS = (("generic", "generic programs", "#0072B2", "o"),
              ("fibre", "conic fibre", "#D55E00", "s"),
              ("mf", "matrix-free", "#009E73", "^"))


def _fast_median_by_n(cells, key):
    """Median over the cells of each n of the per-cell median (key); cells whose value is None are skipped."""
    by = {}
    for c in cells:
        if "skipped" in c or c.get(key) is None:
            continue
        by.setdefault(c["n"], []).append(c[key])
    ns = sorted(by)
    return np.array(ns, dtype=float), np.array([np.median(by[n]) for n in ns])


def figS_fast(out_dir, bench="strengthen/out_fast/bench_fastsdp.json",
              fullrank="strengthen/out_fast_fullrank/bench_fastsdp.partial.json"):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullFormatter
    plt = _plt()
    with open(bench) as fh:
        B = json.load(fh)
    with open(fullrank) as fh:
        F = json.load(fh)
    fig = plt.figure(figsize=(7.0, 2.6))
    ax_a = fig.add_subplot(1, 3, 1)
    ax_b = fig.add_subplot(1, 3, 2, sharey=ax_a)
    ax_c = fig.add_subplot(1, 3, 3)
    # (a) main design and (b) full-rank design: median seconds per pair against n-bar
    for ax, data, title in ((ax_a, B, "(a) main design"), (ax_b, F, "(b) full-rank design (post hoc)")):
        for key, label, colour, marker in FAST_PATHS:
            ns, med = _fast_median_by_n(data["cells"], "median_" + key)
            ax.loglog(ns, med, marker=marker, ms=3.5, lw=1.2, color=colour, label=label)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel(r"$\bar n$")
        ax.set_ylabel("seconds per pair")
        ax.set_xticks([4, 8, 16, 32, 64, 96])
        ax.set_xticklabels(["4", "8", "16", "32", "64", "96"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(3.5, 110)
        ax.grid(True, which="major", color="0.88", lw=0.5)
    ax_a.legend(loc="upper left", frameon=False, handlelength=2.2, borderaxespad=0.2)
    # (c) sweep: total seconds against the number of query pairs; solid n-bar = 16, dashed n-bar = 32
    sw = B["sweep"]
    for n, ls in ((16, "-"), (32, "--")):
        rows = sorted((s for s in sw if s["n"] == n), key=lambda s: s["pairs"])
        pairs = [s["pairs"] for s in rows]
        for key, label, colour, marker in FAST_PATHS:
            ax_c.loglog(pairs, [s[key] for s in rows], ls=ls, marker=marker, ms=3.5, lw=1.2, color=colour)
    ax_c.set_title("(c) many pairs", fontsize=8)
    ax_c.set_xlabel("query pairs")
    ax_c.set_ylabel("total seconds")
    ax_c.grid(True, which="major", color="0.88", lw=0.5)
    ax_c.legend(handles=[Line2D([], [], color="0.2", ls="-", lw=1.2, label=r"$\bar n=16$"),
                         Line2D([], [], color="0.2", ls="--", lw=1.2, label=r"$\bar n=32$")],
                loc="upper left", frameon=False, fontsize=6, handlelength=2.2, borderaxespad=0.2)
    fig.tight_layout(w_pad=0.8)
    _save(fig, out_dir, "figS_fast")
    plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1:] or ["fig5_finite_n", "fig6_coverage", "fig7_dm_shares", "fig8_g2f_ceiling", "fig9_ratio_n", "figS_fast"]
    for w in which:
        globals()[w](OUT)
