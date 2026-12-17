"""Result figures of paper_sc/main.tex (Figs. 5-8 and the exploratory speed-up figure). STUBS: the panels are planned before the
confirmatory outputs are unblinded; the readers of out_v44 are filled in at the fill step, after the verdict.

Do not run before the confirmatory run has ended (it reads out_v44/, which is blinded while the run is in progress).

Planned panels (one function each; output PDF in paper_sc/figs/results/):
  fig5_finite_n      identified-risk relative error against n (20 000, 80 000, 320 000; log-log) for NL3b (linear basis) and
                     NL3-poly2, mean over seeds with seed-bootstrap 95 % intervals, the 3 % / 5 % thresholds and the population
                     tolerance as horizontal lines (RESULT FINITE_N, N1_n, N4_n).
  fig6_coverage      certificate coverage by rule (L_id, minimax-regret, minimax, zero-skew) and unit family (gain-rotation,
                     synthetic in-model by n, misspecified, dm_control), betting bound and asymptotic bound side by side; the
                     nominal 0.95 line; exceedance counts printed above the bars; median bound/risk ratio as a second panel
                     (RESULT C1_strict, C1_dm, C1_misspec, C3_clt).
  fig7_dm_shares     dm_control cells R-MD, R-GO, F-MD, F-GO, R-NL: share (100 (R_blind - R) / R_blind) by arm (oracle, L_id,
                     HH single, HH best-of-4, reuse, blind) with seed ranges (RESULT D1_oracle, D2_gain, D3_vs_hh).
  fig8_g2f_ceiling   G2F primary folds: per fold, privileged-oracle share against shrunk-reuse share (one point per fold), the
                     diagonal, the registered +2 share-point line, and the PI-UN share as a second marker; marginal headroom
                     histogram (RESULT G_R1_oracle, G_primary).
  figS_fast          exploratory: time per pair, generic SDP against fibre solver, by n (log-log), and total time against the
                     number of query pairs (RESULT FAST_speedup; reads strengthen/out_fast/bench_fastsdp.json).
"""
import json
import os
import sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "paper_sc", "figs", "results")


def _todo(name, keys):
    raise NotImplementedError(f"{name}: fill after the verdict from {keys}")


def fig5_finite_n(out_dir):
    _todo("fig5_finite_n", "out_v44 W1 finite-n summary (N1_n, N4_n, seed bootstrap)")


def fig6_coverage(out_dir):
    _todo("fig6_coverage", "out_v44 W3 coverage tables (C1_*, C3_clt, exceedances)")


def fig7_dm_shares(out_dir):
    _todo("fig7_dm_shares", "out_v44 W2-b shares by cell and arm")


def fig8_g2f_ceiling(out_dir):
    _todo("fig8_g2f_ceiling", "out_v44 G2F per-fold shares (oracle, shrunk reuse, PI-UN)")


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
