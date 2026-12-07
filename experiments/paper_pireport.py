"""Report of the partial-identification experiments G1-G6 (internal/THEORY_v2.md section 9, commit 0b5453f) -> results/paper/PI.md and PI.json.
usage: python3 experiments/paper_pireport.py [--no-tests]
Reads the raw files pi_g1_*, pi_g2_*, pi_g4, pi_g6_*, g5_* / g5cert_* (G5) and pi_* / picert_* (G3) and the cached deterministic arms pi_det_<cell>.json.
The G5 criteria S1-S9 are the ones PRE-SPECIFIED in internal/THEORY_v2.md at commit 0b5453f, section 9.6; they are evaluated exactly as stated there,
with the operationalisations listed in the S-section below (the spec leaves a few details open: marked 'operationalised')."""
import sys, os, json, glob, subprocess, time
sys.path.insert(0, "/home/user/world_models"); sys.path.insert(0, "/home/user/world_models/experiments")
import numpy as np
from paper_common import RAWP, PAPER, load_cell, ensure_data
from cwk import runner as RN, metrics as M, cells

OUT_MD, OUT_JSON = f"{PAPER}/PI.md", f"{PAPER}/PI.json"
G5_CELLS = ["GROT_E2o", "GROT_E2o_off", "GROT_E2o_weak", "GROT_E1o"]
G3_CELLS = ["E1o_P", "E2o_P", "E3o_P", "E1o_rd2", "E2o_rd2", "E3o_rd2", "MIS_E2o", "MIS_E2o_nooff", "hand_affine100", "E1_nu80_gain_iid50", "cup"]
UPSTREAM_CELLS = ["hand_affine100", "cup"]
PI_ARMS = ["pi_minimax", "pi_centre", "pi_lsym", "pi_minimax_N"]
EXPL_ARMS = ["pi_minimax_p", "pi_centre_p", "pi_centre_r"]
JS = {}                                    # everything that goes to PI.json
MD = []


def md(s=""):
    MD.append(s)


def f(x, p=2):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{p}f}"


def table(header, rows):
    md("| " + " | ".join(header) + " |")
    md("|" + "|".join(["---"] * len(header)) + "|")
    for r in rows:
        md("| " + " | ".join(str(c) for c in r) + " |")
    md()


def mean_sd(x, p=2):
    x = np.asarray(x, float)
    return f"{x.mean():.{p}f} ({x.std(ddof=1):.{p}f})" if len(x) > 1 else f"{x.mean():.{p}f}"


# ------------------------------------------------------------------------------------------------------------------ G1
def g1():
    md("## G1: synthetic worlds of R5 (spec 9.2)")
    md("Population values: exact Gamma (eta = 0), 3000 test pairs; measured: n = 200000 factual samples, 3 seeds, 3000 test pairs, R^2 in %. "
       "`pi_*` use eta_b = max(1.05 tau, eta_n(0.05)); `pi_*_s` (exploratory, not pre-specified) use eta = 1.05 tau + 1e-3 scale.")
    spec = {"channel_syn2": dict(oracle=79.6, reuse=40.0, A0=79.6, Lsym=72.3, minimax=79.6, worst=79.6),
            "rotation_plusJ": dict(oracle=99.8, reuse=45.2, A0=61.9, Lsym=61.9, minimax=61.9, worst=-51.8),
            "misalign_only": dict(oracle=98.7, reuse=-99.2, A0=None, Lsym=98.2, minimax=98.7, worst=98.7),
            "misalign_offset": dict(oracle=65.5, reuse=-14.7, A0=43.1, Lsym=61.7, minimax=65.5, worst=65.5)}
    res = {}
    for w in spec:
        rs = [json.load(open(p)) for p in sorted(glob.glob(f"{RAWP}/pi_g1_{w}_s*.json"))]
        if not rs:
            continue
        res[w] = rs
    JS["G1"] = {}
    rows, rows2, rows3 = [], [], []
    for w, rs in res.items():
        g = lambda k, sub=None: [(r[sub][k] if sub else r[k]) for r in rs]
        pop = {k: np.mean([r["population_pred_r2"][k] for r in rs]) for k in rs[0]["population_pred_r2"]}
        meas = {k: [r["measured_r2"][k] for r in rs] for k in rs[0]["measured_r2"]}
        rest4 = np.array([[v for k, v in r["restarts_r2"].items() if k.startswith("R4_")] for r in rs]).ravel()
        restR = np.array([[v for k, v in r["restarts_r2"].items() if k.startswith(f"R{rs[0]['r_true']}_")] for r in rs]).ravel() if rs[0]["r_true"] != 4 else rest4
        hi = (rest4 > 0.9 * max(rest4.max(), 1)).mean() if rest4.max() > 90 else None
        sp = spec[w]
        rows.append([w, f"{sp['oracle']} / {mean_sd([m for m in meas['oracle']], 1)}", f"{sp['reuse']} / {mean_sd(meas['rr'] if 'rr' in meas else meas['reuse'], 1)}",
                     f"{sp['A0']} / {f(pop['pop_A0'], 1)}", f"{sp['Lsym']} / {mean_sd(meas['pi_lsym'], 1)} (pop {f(pop['pop_lsym'], 1)})",
                     f"{sp['minimax']} / {mean_sd(meas['pi_minimax'], 1)} (pop {f(pop['pop_minimax'], 1)})", f"{sp['worst']} / {f(pop['pop_worst_lift'], 1)}"])
        rows2.append([w, mean_sd(meas["pi_minimax"], 2), mean_sd(meas["pi_centre"], 2), mean_sd(meas["pi_lsym"], 2), mean_sd(meas["pi_minimax_s"], 2), mean_sd(meas["pi_centre_s"], 2),
                      f"{np.min(rest4):.1f} / {np.median(rest4):.1f} / {np.max(rest4):.1f} (sd {np.std(rest4):.1f})", f"{(rest4 > 90).mean():.2f} / {(rest4 < 0).mean():.2f}"])
        ints = [r["intervals"] for r in rs]
        arms = list(ints[0].keys())
        ins = np.mean([[i[a]["inside"] for a in arms] for i in ints]); ins_s = np.mean([[i[a]["inside_s"] for a in arms] for i in ints])
        wid_reuse = np.mean([i["reuse"]["hi_r2"] - i["reuse"]["lo_r2"] for i in ints]); wid_reuse_s = np.mean([(i["reuse"]["hi_s"] - i["reuse"]["lo_s"]) / i["reuse"]["measured"] * 100 for i in ints])
        misg = [m_ - o for m_, o in zip(meas["pi_minimax"], meas["oracle"])]; misg_s = [m_ - o for m_, o in zip(meas["pi_minimax_s"], meas["oracle"])]
        rows3.append([w, f"{ins:.2f} / {ins_s:.2f}", f"{wid_reuse:.1f} / {wid_reuse_s:.2f}", f"{np.mean([r['lam_min_T'] for r in rs]):.3f} abs. / {np.mean([r['lam_min_T_scaled'] for r in rs]):.3f} scaled (true Gamma_S: {np.mean([r['lam_min_T_true'] for r in rs]):.3f} abs.)",
                      f"{np.mean(misg):.2f} / {np.mean(misg_s):.2f}", f"{np.mean([r['eta'] for r in rs]):.3f} / {np.mean([r['eta_small'] for r in rs]):.4f}",
                      f"{np.mean([r['mm_sdp_vs_closed_maxdev'] for r in rs]):.3f}"])
        JS["G1"][w] = dict(population_pred_r2=pop, measured_r2={k: [float(x) for x in v] for k, v in meas.items()}, restarts_r4=rest4.tolist(), inside_frac=[float(ins), float(ins_s)],
                           box_alpha_est=[r["box_alpha"] for r in rs], box_alpha_small=[r["box_alpha_small"] for r in rs], box_alpha_pop=rs[0]["box_alpha_pop"], alpha_true=rs[0]["alpha_true"],
                           lam_min_T_scaled=[r["lam_min_T_scaled"] for r in rs], eta=[r["eta"] for r in rs], eta_small=[r["eta_small"] for r in rs],
                           intervals=[r["intervals"] for r in rs], median_diam_M=[r["median_diam_M"] for r in rs])
    table(["world", "oracle (spec / measured)", "reuse (spec / measured)", "A=0 (spec / pop.)", "L_sym (spec / measured)", "minimax = centre (spec / measured)", "worst lift (spec / pop.)"], rows)
    table(["world", "pi_minimax", "pi_centre", "pi_lsym", "pi_minimax_s*", "pi_centre_s*", "20 single restarts rank 4: min / median / max", "frac > 90 / frac < 0"], rows2)
    table(["world", "linear arms inside interval (eta / eta_s)", "reuse interval width, R^2 points (eta / eta_s)", "lambda_min(T^)", "pi_minimax - oracle (eta / eta_s)", "eta / eta_s", "max |L_closed form - L_(7.1)|"], rows3)
    md("Criteria (spec 9.2), verdicts: ")
    out = []
    if "rotation_plusJ" in JS["G1"]:
        r = JS["G1"]["rotation_plusJ"]
        bim = (np.mean(np.array(r["restarts_r4"]) > 90), np.mean(np.array(r["restarts_r4"]) < 0))
        pis = [np.mean(r["measured_r2"][k]) for k in ("pi_minimax", "pi_centre", "pi_lsym")]
        sd_seeds = max(np.std(r["measured_r2"][k], ddof=1) for k in ("pi_minimax", "pi_centre", "pi_lsym"))
        out.append(f"* rotation_plusJ: single restarts bimodal: {bim[0]:.2f} of restarts above 90 and {bim[1]:.2f} below 0 (rest in between: {1 - bim[0] - bim[1]:.2f}); PI rules {min(pis):.1f}..{max(pis):.1f} with seed sd up to {sd_seeds:.2f}.")
    for w in ("misalign_only", "misalign_offset"):
        if w in JS["G1"]:
            r = JS["G1"][w]
            gap = np.mean(r["measured_r2"]["pi_minimax"]) - np.mean(r["measured_r2"]["oracle"]); gap_s = np.mean(r["measured_r2"]["pi_minimax_s"]) - np.mean(r["measured_r2"]["oracle"])
            out.append(f"* {w}: pi_minimax - oracle = {gap:.2f} (eta_n), {gap_s:.2f} (exploratory small eta); lambda_min(T^)/scale = {np.mean(r['lam_min_T_scaled']):.3f}.")
    for o in out:
        md(o)
    md()


# ------------------------------------------------------------------------------------------------------------------ G2
def g2():
    md("## G2: existing real cells, exact means (spec 9.3)")
    md("Score = 100 (1 - loss / blind loss), within-parent counterfactual loss against the simulated truth; `pi_*` with eta = max(1.05 tau, eta_n(0.05)) (Algorithm 1); `pi_*_p`: "
       "exploratory pilot eta = 1.05 tau + 1e-3 scale (not pre-specified). Boxes: scaled skew coordinates alpha_01, alpha_02, alpha_12 (units of tr(T)/n); relative width = widest box "
       "extent. HH lifts: 20 single restarts, rank 4, nugget 1e-3.")
    spec = {"E1o_P": dict(lam=0.003, reuse=49.3, lsym=74.0, mm=81.7, hh="81.7-81.8"), "E1o_rd2": dict(lam=-0.006, reuse=61.6, lsym=79.2, mm=85.5, hh="85.5-85.6"),
            "E2o_P": dict(lam=-0.041, reuse=50.6, lsym=74.8, mm=81.7, hh="81.9"), "E2o_rd": dict(lam=-0.020, reuse=-100.4, lsym=94.0, mm=93.5, hh="94.3"),
            "E2o_rd2": dict(lam=-0.012, reuse=63.9, lsym=73.6, mm=74.6, hh="74.2-74.4"), "MIS_E2o": dict(lam=-0.769, reuse=51.0, lsym=80.0, mm=93.3, hh="94.9-95.0"),
            "MIS_E2o_nooff": dict(lam=-1.502, reuse=-95.7, lsym=99.2, mm=99.3, hh="99.4")}
    JS["G2"] = {}
    for nb in (1, 8):
        md(f"### {nb} bin(s)")
        rows, rows2, rows3 = [], [], []
        for c in spec:
            p = f"{RAWP}/pi_g2_{c}_b{nb}.json"
            if not os.path.exists(p):
                continue
            r = json.load(open(p))
            bi = r["bins_info"]
            w = np.array([b["n_parents"] for b in bi], float); w /= w.sum()
            lam = float(sum(wi * b["lam_min_over_scale"] for wi, b in zip(w, bi))); tau = float(sum(wi * b["tau_over_scale"] for wi, b in zip(w, bi)))
            eta_n = float(sum(wi * b["eta_n_over_scale"] for wi, b in zip(w, bi))); eta_p = float(sum(wi * b["eta_p_over_scale"] for wi, b in zip(w, bi)))
            box = np.einsum("b,bik->ik", w, np.array([b["box_scaled"] for b in bi])); box_p = np.einsum("b,bik->ik", w, np.array([b["box_scaled_p"] for b in bi]))
            relw = float(np.max(box[:, 1] - box[:, 0])); relw_p = float(np.max(box_p[:, 1] - box_p[:, 0]))
            sc = r["score"]; lifts = np.array(sc["lifts"])
            ins = [[a["inside"] for a in iv["arms"].values()] for iv in r["intervals"]]; ins_p = [[a["inside_p"] for a in iv["arms"].values()] for iv in r["intervals"]]
            reuse_w = np.mean([(iv["arms"]["reuse"]["hi"] - iv["arms"]["reuse"]["lo"]) / iv["arms"]["reuse"]["measured"] for iv in r["intervals"]])
            reuse_wp = np.mean([(iv["arms"]["reuse"]["hi_p"] - iv["arms"]["reuse"]["lo_p"]) / iv["arms"]["reuse"]["measured"] for iv in r["intervals"]])
            sp = spec[c]
            rows.append([c, f"{lam:.3f} (spec {sp['lam']})", f"{tau:.3f}", f"{eta_n:.3f} / {eta_p:.4f}", ", ".join(f"[{a:.2f}, {b_:.2f}]" for a, b_ in box), f"{relw:.2f}",
                         ", ".join(f"[{a:.2f}, {b_:.2f}]" for a, b_ in box_p), f"{relw_p:.2f}", ", ".join(f"{x:.2f}" for x in (r["alpha_true_scaled"] or []))])
            rows2.append([c, f"{sc['reuse']:.1f} ({sp['reuse']})", f"{sc['pi_lsym']:.1f} ({sp['lsym']})", f"{sc['pi_minimax']:.1f}", f"{sc['pi_minimax_p']:.1f} ({sp['mm']})", f"{sc['pi_centre']:.1f}", f"{sc['pi_centre_p']:.1f}",
                          f"{sc['true_pooled_blup']:.1f}", f"{lifts.min():.1f} .. {lifts.max():.1f} ({sp['hh']}), mean {lifts.mean():.1f}"])
            rows3.append([c, f"{np.mean([x for row in ins for x in row]):.2f} / {np.mean([x for row in ins_p for x in row]):.2f}", f"{reuse_w:.3f} / {reuse_wp:.4f}"])
            JS["G2"].setdefault(c, {})[f"b{nb}"] = dict(lam_min_over_scale=lam, tau_over_scale=tau, eta_n_over_scale=eta_n, eta_p_over_scale=eta_p, box_scaled=box.tolist(), box_scaled_p=box_p.tolist(),
                                                      rel_width=relw, rel_width_p=relw_p, score=sc, inside_frac=float(np.mean([x for row in ins for x in row])), inside_frac_p=float(np.mean([x for row in ins_p for x in row])),
                                                      reuse_rel_width=float(reuse_w), reuse_rel_width_p=float(reuse_wp), alpha_true_scaled=r["alpha_true_scaled"], intervals=r["intervals"])
        table(["cell", "lambda_min(T^)/scale (spec)", "tau/scale", "eta_n / eta_p (scale)", "box (eta_n)", "rel. width", "box (eta_p)", "rel. width (eta_p)", "privileged pooled alpha (scaled)"], rows)
        table(["cell", "reuse (spec)", "L_sym (spec)", "pi_minimax", "pi_minimax_p* (spec 'minimax lift')", "pi_centre", "pi_centre_p*", "true pooled BLUP", "HH single lifts min..max (spec)"], rows2)
        table(["cell", "all linear arms inside interval (eta_n / eta_p)", "reuse interval width / measured risk (eta_n / eta_p)"], rows3)
    md("Expectation checks (spec 9.3), 1 bin, pilot eta: relative width < 0.1 on gain(+offset) and misalignment cells, E2o_rd2 wider, PI rules within 1 point of HH, L_sym 6-15 below: "
       + "; ".join(f"{c}: width_p {JS['G2'][c]['b1']['rel_width_p']:.2f}, centre_p - HHmean {JS['G2'][c]['b1']['score']['pi_centre_p'] - np.mean(JS['G2'][c]['b1']['score']['lifts']):+.2f}, "
                   f"minimax_p - HHmean {JS['G2'][c]['b1']['score']['pi_minimax_p'] - np.mean(JS['G2'][c]['b1']['score']['lifts']):+.2f}, L_sym - HHmean {JS['G2'][c]['b1']['score']['pi_lsym'] - np.mean(JS['G2'][c]['b1']['score']['lifts']):+.2f}"
                   for c in JS["G2"] if "b1" in JS["G2"][c]))
    md()


# ------------------------------------------------------------------------------------------------------------------ real pipeline helpers
def det_cell(name):
    p = f"{RAWP}/pi_det_{name}.json"
    if os.path.exists(p):
        return json.load(open(p))
    w, cell = load_cell(name, need_dev=False)
    det = RN.deterministic(cell, extras=False, log=lambda *a, **k: None)
    g = cell.primary
    idx = cell.groups[g]
    truth = np.asarray(cell.pop["truth"])
    out = dict(primary=g, var=M.target_variance(truth, idx), N=int(truth.shape[0]), d=len(idx), channels=[c.get("kind") for c in w.channels],
               det={k: np.asarray(v).tolist() for k, v in det[g].items()})
    json.dump(out, open(p, "w"))
    return out


def load_acc(tag, cell, nseeds):
    from paper_common import get_world
    fname = get_world(cell).name                 # run_seeds names raw files by the world name (e.g. MIS_E2o -> MIS_E2o_tanh_iid100)
    raws = []
    for s in range(nseeds):
        p = f"{RAWP}/{tag}_{fname}_s{s}.json"
        if os.path.exists(p):
            raws.append(json.load(open(p)))
    return raws


def r2_of(loss, var):
    return 100 * (1 - float(np.mean(loss)) / var)


def cell_arm_table(tag, cell, nseeds):
    """Per arm and seed R^2 and transport share. Returns dict or None."""
    raws = load_acc(tag, cell, nseeds)
    if not raws:
        return None
    dc = det_cell(cell)
    g, var = dc["primary"], dc["var"]
    r2o = r2_of(dc["det"]["oracle"], var)
    arms = set.intersection(*[set(r["losses"]) for r in raws])
    out = dict(n_seeds=len(raws), r2_oracle=r2o, var=var, arms={}, diag=[r["diag"] for r in raws], channels=dc["channels"])
    for a in arms:
        r2 = [r2_of(r["losses"][a][g], var) for r in raws]
        out["arms"][a] = dict(r2=r2, share=[100 * (x - r2o) / (100 - r2o) for x in r2])
    for k in ("rr_exact", "oracle_kernel", "oracle"):
        r2 = r2_of(dc["det"][k], var)
        out["arms"][k + "*"] = dict(r2=[r2] * len(raws), share=[100 * (r2 - r2o) / (100 - r2o)] * len(raws))
    return out


def single_stats(t, key="share"):
    """over seeds x restarts and the per-seed statistics of hh_single_1..20."""
    S = np.array([[t["arms"][f"hh_single_{k}"][key][s] for k in range(1, 21)] for s in range(t["n_seeds"])])
    return S


def arm_rows(t, arms, key="share"):
    rows = []
    for a in arms:
        if a in t["arms"]:
            rows.append([a, mean_sd(t["arms"][a]["r2"]), mean_sd(t["arms"][a]["share"])])
    return rows


# ------------------------------------------------------------------------------------------------------------------ G5
def cert_stats(tag, cell, nseeds):
    rs = []
    for s in range(nseeds):
        p = f"{RAWP}/{tag}cert_{cell}_s{s}.json"
        if os.path.exists(p):
            rs.append(json.load(open(p)))
    return rs


def pooled_alpha12(cell):
    """Privileged pooled alpha_12 (scaled) of the evaluation population (exact per-parent means), as in 9.6 'privileged pooled alpha_12'."""
    from paper_pi_g2 import load_exact, pooled_true_gamma
    from cwk import pid
    X = load_exact(cell)
    q, d = X["q"], X["d"]
    G = pooled_true_gamma(X, q)
    res, psi, E, K = X["res"], X["psi"], X["E"], X["K"]
    Pall = np.concatenate([np.repeat(psi[:, k], E, 0) for k in range(K)]); rall = np.concatenate([res[:, :, k].reshape(-1, d) for k in range(K)])
    scale = float(np.trace(pid.moment_regression(Pall, rall)["T"]) / (q * d))
    Fs, idx = pid.gen_basis(q, d)
    return [float(np.sum(G * F) / np.sum(F * F) / scale) for F in Fs], [list(i) for i in idx]


def g5():
    md("## G5: gain-plus-rotate cells (spec 9.6)")
    md("**Criteria S1-S9 are the ones pre-specified in `internal/THEORY_v2.md` at commit 0b5453f (section 9.6); cells, sizes, arms and criteria were not changed after any result was seen.** "
       "Transport share = 100 (R^2 - R^2_O) / (100 - R^2_O), R^2_O the R^2 of the outcome-blind oracle. Protocol P-acc: existing cross-fitted pipeline, 8 bins, learned mean, "
       "5 fit seeds; P-cert: three-way episode split 50/30/20. Arms `pi_*` use Algorithm 1 with eta_b = max(1.05 tau_b, eta_n(0.05)); `*_p` arms are exploratory (not pre-specified).")
    JS["G5"] = {"criteria_source": "internal/THEORY_v2.md @ 0b5453f, section 9.6", "cells": {}}
    T = {c: cell_arm_table("g5", c, 5) for c in G5_CELLS}
    for c, t in T.items():
        if t is None:
            md(f"*{c}: no results yet.*")
            continue
        md(f"### {c} ({t['n_seeds']} seeds; R^2_O = {t['r2_oracle']:.2f}%)")
        arms = ["trained", "rr_learned", "hh_global", "hh_binned_nug"] + PI_ARMS + EXPL_ARMS + ["oracle_kernel_lm", "oracle_kernel*", "rr_exact*", "oracle*"]
        rows = arm_rows(t, arms)
        S = single_stats(t)
        rows.append(["hh_single_1..20 (pooled over seeds x restarts)", f"mean {np.mean([t['arms'][f'hh_single_{k}']['r2'][s] for s in range(t['n_seeds']) for k in range(1, 21)]):.2f}",
                     f"mean {S.mean():.2f}, min {S.min():.2f}, max {S.max():.2f}, sd {S.std(ddof=1):.2f}"])
        table(["arm", "R^2 % mean (sd over seeds)", "transport share % mean (sd over seeds)"], rows)
        JS["G5"]["cells"][c] = dict(r2_oracle=t["r2_oracle"], arms={a: v for a, v in t["arms"].items()}, hh_single_share=S.tolist(), diag=t["diag"])
    # --- criteria
    md("### Criteria S1-S9 (pre-specified at 0b5453f)")
    offset_cells = ["GROT_E2o_off", "GROT_E2o_weak"]; main_cells = ["GROT_E2o", "GROT_E1o"]
    verdict = {}
    rows = []
    CER = {c: cert_stats("g5", c, 5) for c in G5_CELLS}
    pa = {}
    for c in main_cells:
        pa[c] = pooled_alpha12(c) if os.path.exists(glob.glob(f"/home/user/world_models/results/cwk/data/{c}_pop_*.npz")[0] if glob.glob(f"/home/user/world_models/results/cwk/data/{c}_pop_*.npz") else "") else None
    for c in offset_cells:
        pa[c] = pooled_alpha12(c) if glob.glob(f"/home/user/world_models/results/cwk/data/{c}_pop_*.npz") else None
    ok = lambda b: "PASS" if b else "FAIL"
    cells_done = [c for c in G5_CELLS if T[c] is not None and T[c]["n_seeds"] == 5]
    if len(cells_done) < 4:
        md(f"*Incomplete: cells with all 5 seeds: {cells_done}. Verdicts below cover those cells only.*")
        md()
    V = {k: {} for k in ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9")}
    for c in cells_done:
        t = T[c]; a = t["arms"]; S = single_stats(t)
        sh = lambda k: np.array(a[k]["share"])
        main = c in main_cells
        # S1
        thr1 = 10 if main else 3
        v = float(S.std(ddof=1)); V["S1"][c] = dict(value=v, threshold=thr1, passed=bool(v >= thr1), pilot=dict(GROT_E2o=20.4, GROT_E1o=22.3, GROT_E2o_off=6.7, GROT_E2o_weak=7.1)[c])
        # S2
        v = {k: float(sh(k).std(ddof=1)) for k in ("pi_minimax", "pi_centre")}; V["S2"][c] = dict(value=v, threshold=1.5, passed=bool(max(v.values()) <= 1.5))
        # S3
        thr3 = 20 if main else 5
        d3 = sh("pi_minimax") - S.min(1); V["S3"][c] = dict(value=float(d3.mean()), threshold=thr3, passed=bool(d3.mean() >= thr3), alt_global_min=float(sh("pi_minimax").mean() - S.min()),
                                                           pilot=dict(GROT_E2o=45, GROT_E1o=37, GROT_E2o_off=10, GROT_E2o_weak=11)[c])
        # S4
        d4 = sh("pi_centre") - S.mean(1); V["S4"][c] = dict(value=float(d4.mean()), per_seed=d4.tolist(), interval=[-3, 4], passed=bool(-3 <= d4.mean() <= 4),
                                                           pilot=dict(GROT_E2o=1.1, GROT_E2o_off=2.1, GROT_E2o_weak=0.9, GROT_E1o=-1.1)[c])
        # S5 (main cells)
        if main:
            b1 = float((S.max(1) - sh("pi_minimax")).mean()); b2 = float((sh("oracle_kernel_lm") - sh("pi_minimax")).mean()); b3 = float((sh("oracle_kernel*") - sh("pi_minimax")).mean())
            V["S5"][c] = dict(best_hh_single_minus_pi_minimax=b1, oracle_kernel_lm_minus_pi_minimax=b2, oracle_kernel_exact_minus_pi_minimax=b3, threshold=8, passed=bool(b1 >= 8 and b2 >= 8),
                              pilot=dict(GROT_E2o=15.6, GROT_E1o=14.4)[c])
        # S6
        diag = a and t["diag"]
        widths, lo0, hi0, contains0 = [], [], [], []
        for dg in diag:
            bins = [b for b in dg["pi_bins"] if b is not None]
            w_ = np.array([b["n"] for b in bins], float); w_ /= w_.sum()
            lo = float(sum(wi * b["box"][2][0] for wi, b in zip(w_, bins))); hi = float(sum(wi * b["box"][2][1] for wi, b in zip(w_, bins)))
            lo0.append(lo); hi0.append(hi); widths.append(hi - lo); contains0.append(lo <= 0 <= hi)
        thr6 = 1.0 if main else 0.6
        priv = pa[c][0][2] if pa.get(c) else None
        within = [bool(l - 0.05 <= priv <= h + 0.05) for l, h in zip(lo0, hi0)] if priv is not None else [None]
        V["S6"][c] = dict(width_mean=float(np.mean(widths)), width_min=float(np.min(widths)), box_mean=[float(np.mean(lo0)), float(np.mean(hi0))], contains_zero_all=bool(all(contains0)), threshold=thr6,
                          privileged_alpha12=priv, privileged_within_all=bool(all(within)) if priv is not None else None,
                          passed=bool(all(contains0) and min(widths) >= thr6 and (priv is None or all(within))), pilot_width=dict(GROT_E2o=1.56, GROT_E1o=1.45, GROT_E2o_off=1.00, GROT_E2o_weak=1.03)[c],
                          box_pilot_eta=[float(np.mean([sum(b["n"] * b["box_p"][2][0] for b in dg["pi_bins"] if b) / sum(b["n"] for b in dg["pi_bins"] if b) for dg in diag])),
                                         float(np.mean([sum(b["n"] * b["box_p"][2][1] for b in dg["pi_bins"] if b) / sum(b["n"] for b in dg["pi_bins"] if b) for dg in diag]))])
        # S7
        cs = CER[c]
        ins = [bool(x["reuse_identified_inside_ci"]) for x in cs]
        rr = np.array(a["rr_learned"]["share"])
        V["S7"][c] = dict(identified_inside_bootstrap_ci=ins, reuse_identified=[x["reuse_identified_overall"] for x in cs], reuse_measured=[x["reuse_measured_overall"] for x in cs],
                          reuse_ci=[x["reuse_measured_ci"] for x in cs], blind_measured=[x["blind_measured_overall"] for x in cs], rr_learned_share_mean=float(rr.mean()),
                          popmarg_identified=[x.get("reuse_identified_popmarginals_all_parents") for x in cs], measured_all_parents=[x.get("reuse_measured_all_parents") for x in cs],
                          passed_identity=bool(len(ins) > 0 and all(ins)),
                          far_below_blind=(bool(rr.mean() <= -50) if c in ("GROT_E2o", "GROT_E1o") else None))
        V["S7"][c]["passed"] = bool(V["S7"][c]["passed_identity"] and (V["S7"][c]["far_below_blind"] in (True, None)))
        # S8
        if main:
            v = float(sh("hh_binned_nug").std(ddof=1)); V["S8"][c] = dict(value=v, threshold=5, passed=bool(v >= 5), mean_share=float(sh("hh_binned_nug").mean()))
    # S9
    cov, tot = 0, 0
    per_cell_cov = {}
    for c in cells_done:
        cs = CER[c]
        cc = [bool(b["arms"]["pi_minimax"]["covered"]) for x in cs for b in x["per_bin"] if b]
        per_cell_cov[c] = (int(sum(cc)), len(cc)); cov += sum(cc); tot += len(cc)
    cov20, tot20 = 0, 0
    for c in cells_done:
        for x in CER[c]:
            for b in x["per_bin"]:
                if b and b["n_parents"] >= 20:
                    tot20 += 1; cov20 += int(b["arms"]["pi_minimax"]["covered"])
    if tot:
        V["S9"]["all"] = dict(covered_bins_ge20_parents=int(cov20), total_bins_ge20_parents=int(tot20), covered=int(cov), total=int(tot), fraction=cov / tot, threshold=0.90, passed=bool(cov / tot >= 0.90), per_cell=per_cell_cov)
    JS["G5"]["S"] = V
    rows = []
    desc = {"S1": "restart arbitrariness: sd of hh_single over seeds x restarts >= 10 (E2o, E1o) / >= 3 (offset cells)", "S2": "determinism: seed sd of pi_minimax and pi_centre <= 1.5 on every cell",
            "S3": "worst case: pi_minimax - worst hh_single >= 20 (E2o, E1o) / >= 5 (offset), per seed then averaged", "S4": "no loss on average: pi_centre - mean(hh_single) in [-3, +4]",
            "S5": "not the oracle: best hh_single and oracle_kernel_lm exceed pi_minimax by >= 8 (E2o, E1o)", "S6": "set: pooled-over-bins box of scaled alpha_12 contains 0, width >= 1.0 (E2o, E1o) / >= 0.6 (offset), privileged value inside up to 0.05",
            "S7": "identified reuse risk inside bootstrap interval; reuse far below blind on no-offset cells (operationalised: rr_learned transport share <= -50)", "S8": "shipped HH: seed sd of hh_binned_nug >= 5 on E2o, E1o",
            "S9": "fold-C upper bounds cover pi_minimax measured risk in >= 90% of (cell, seed, bin)"}
    md("Operationalisations where the spec is silent: sd with ddof = 1; S3/S4/S5 are computed per fit seed (same mean predictor) and averaged over seeds ('worst' = minimum over the 20 restarts of the same seed); "
       "S6 'pooled over bins' = bin-size weighted mean of the per-bin box of the estimated set (Algorithm 1 eta), required in every seed; the privileged value is the pooled cross-world regression on the evaluation "
       "population with exact means, scaled by the pooled moment scale; S7 'far below the blind rule' was not quantified in the spec, taken as transport share of reuse (`rr_learned`) <= -50 % (half the pilot's -103/-112, which are on the same blind-referenced scale); "
       "S7 identified value = K_s, M from the fold-B nearest completable matrix, compared with a 2000-resample parent bootstrap interval of the measured reuse risk (overall, all bins); "
       "S9 uses the per-query dual certificates (7.1) averaged over the bin's queries, 95 % one-sided, fold C.")
    md()
    for s in ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9"):
        if not V[s]:
            continue
        md(f"**{s}** ({desc[s]})")
        md()
        if s == "S9":
            v = V[s]["all"]
            md(f"* all cells: {v['covered']}/{v['total']} = {v['fraction']:.3f} (threshold 0.90) -> **{ok(v['passed'])}**; [sensitivity, not the criterion: bins with >= 20 evaluation parents {v['covered_bins_ge20_parents']}/{v['total_bins_ge20_parents']}]; per cell: " + ", ".join(f"{c} {a}/{b}" for c, (a, b) in v["per_cell"].items()))
        else:
            for c, v in V[s].items():
                if s == "S1":
                    md(f"* {c}: sd = {v['value']:.2f} (threshold {v['threshold']}; pilot {v['pilot']}) -> **{ok(v['passed'])}**")
                elif s == "S2":
                    md(f"* {c}: sd pi_minimax {v['value']['pi_minimax']:.2f}, pi_centre {v['value']['pi_centre']:.2f} (threshold 1.5) -> **{ok(v['passed'])}**")
                elif s == "S3":
                    md(f"* {c}: {v['value']:.1f} points (threshold {v['threshold']}; pilot {v['pilot']}; vs global minimum over seeds x restarts: {v['alt_global_min']:.1f}) -> **{ok(v['passed'])}**")
                elif s == "S4":
                    md(f"* {c}: {v['value']:+.2f} (interval [-3, +4]; pilot {v['pilot']:+.1f}) -> **{ok(v['passed'])}**")
                elif s == "S5":
                    md(f"* {c}: best hh_single - pi_minimax = {v['best_hh_single_minus_pi_minimax']:.1f}; oracle_kernel_lm - pi_minimax = {v['oracle_kernel_lm_minus_pi_minimax']:.1f} "
                       f"(exact-mean oracle_kernel*: {v['oracle_kernel_exact_minus_pi_minimax']:.1f}); threshold 8; pilot {v['pilot']} -> **{ok(v['passed'])}**")
                elif s == "S6":
                    md(f"* {c}: mean box [{v['box_mean'][0]:.2f}, {v['box_mean'][1]:.2f}], width {v['width_mean']:.2f} (min over seeds {v['width_min']:.2f}; threshold {v['threshold']}; pilot {v['pilot_width']}), "
                       f"contains 0 in all seeds: {v['contains_zero_all']}, privileged alpha_12 = {f(v['privileged_alpha12'], 3)} inside (+-0.05) in all seeds: {v['privileged_within_all']} "
                       f"[exploratory small-eta box: [{v['box_pilot_eta'][0]:.2f}, {v['box_pilot_eta'][1]:.2f}]] -> **{ok(v['passed'])}**")
                elif s == "S7":
                    md(f"* {c}: identified reuse risk inside the bootstrap interval in {sum(v['identified_inside_bootstrap_ci'])}/{len(v['identified_inside_bootstrap_ci'])} seeds "
                       f"(identified {', '.join(f(x, 3) for x in v['reuse_identified'])}; measured {', '.join(f(x, 3) for x in v['reuse_measured'])}; blind {', '.join(f(x, 3) for x in v['blind_measured'])}); "
                       f"rr_learned transport share {v['rr_learned_share_mean']:.1f}% (far below blind: {v['far_below_blind']}); diagnostic (not the criterion): identified from the evaluation population's own marginals "
                       f"{', '.join(f(x, 3) for x in v['popmarg_identified'])} vs measured (all parents) {', '.join(f(x, 3) for x in v['measured_all_parents'])} -> **{ok(v['passed'])}**")
                elif s == "S8":
                    md(f"* {c}: sd of hh_binned_nug transport share = {v['value']:.2f} (threshold 5; mean share {v['mean_share']:.1f}) -> **{ok(v['passed'])}**")
        md()
    allp = {s: all(v["passed"] for v in V[s].values()) if s != "S9" else V[s].get("all", {}).get("passed") for s in V if V[s]}
    md("Summary: " + ", ".join(f"{s} {ok(p)}" for s, p in allp.items()))
    md()
    JS["G5"]["summary"] = {s: bool(p) for s, p in allp.items()}
    # exploratory re-evaluation of S2-S5 with the small-eta arms (NOT pre-specified)
    md("### Exploratory re-evaluation of S2-S5 with the small-eta arms `pi_minimax_p`, `pi_centre_p` (eta = 1.05 tau + 1e-3 scale; NOT pre-specified, shown because eta_n(0.05) is large)")
    rows = []
    JS["G5"]["exploratory_p"] = {}
    for c in cells_done:
        t = T[c]; a = t["arms"]; S = single_stats(t); sh = lambda k: np.array(a[k]["share"]); main = c in main_cells
        e = dict(S2_sd_minimax_p=float(sh("pi_minimax_p").std(ddof=1)), S2_sd_centre_p=float(sh("pi_centre_p").std(ddof=1)),
                 S2_sd_centre_r=(float(sh("pi_centre_r").std(ddof=1)) if "pi_centre_r" in a else None), S4_centre_r_minus_mean=(float((sh("pi_centre_r") - S.mean(1)).mean()) if "pi_centre_r" in a else None),
                 S3_minimax_p_minus_worst=float((sh("pi_minimax_p") - S.min(1)).mean()), S4_centre_p_minus_mean=float((sh("pi_centre_p") - S.mean(1)).mean()),
                 S5_best_hh_minus_minimax_p=float((S.max(1) - sh("pi_minimax_p")).mean()))
        JS["G5"]["exploratory_p"][c] = e
        rows.append([c, f"{e['S2_sd_minimax_p']:.2f} / {e['S2_sd_centre_p']:.2f} / {f(e['S2_sd_centre_r'])}", f"{e['S3_minimax_p_minus_worst']:.1f} (>= {20 if main else 5})", f"{e['S4_centre_p_minus_mean']:+.2f} / {f(e['S4_centre_r_minus_mean'])} ([-3, +4])",
                     f"{e['S5_best_hh_minus_minimax_p']:.1f} (>= 8)" if main else "n/a"])
    table(["cell", "S2: seed sd minimax_p / centre_p / centre_r (<= 1.5)", "S3: minimax_p - worst hh_single", "S4: centre_p / centre_r - mean hh_single", "S5: best hh_single - minimax_p"], rows)
    # interval statistics (P-cert)
    md("### G5, P-cert: identified intervals against measured risks (standardised units, evaluation population, about the same mu^) and fold-C certificates")
    rows = []
    for c in G5_CELLS:
        cs = CER[c]
        if not cs:
            continue
        for arm in ["reuse", "blind", "pi_lsym", "pi_minimax", "pi_centre", "pi_minimax_N", "hh_lift"]:
            bins = [b["arms"][arm] for x in cs for b in x["per_bin"] if b and arm in b["arms"]]
            if not bins:
                continue
            rows.append([c, arm, f"{np.mean([b['inside'] for b in bins]):.2f}", f"{np.mean([b['inside_p'] for b in bins]):.2f}", f"{np.median([(b['hi'] - b['lo']) / b['measured'] for b in bins]):.2f}",
                         f"{np.mean([b['covered_agg'] for b in bins]):.2f}", (f"{np.mean([b['covered'] for b in bins]):.2f}" if arm == "pi_minimax" else "")])
    table(["cell", "arm", "measured inside interval (eta_n)", "inside (eta_p, exploratory)", "median interval width / measured risk (eta_n)", "fold-C aggregated-dual UCB covers", "per-query (7.1) UCB covers"], rows)
    JS["G5"]["cert"] = {c: CER[c] for c in G5_CELLS}


# ------------------------------------------------------------------------------------------------------------------ G3
def g3():
    md("## G3: real pipeline arms, 3 seeds (spec 9.4)")
    md("P-acc: existing cross-fitted pipeline (8 bins, learned mean); P-cert: three-way split 50/30/20. Transport share and R^2 as in G5. `pi_*` use Algorithm 1 (eta_n(0.05)); `*_p` exploratory.")
    JS["G3"] = {"cells": {}}
    summary = {}
    for c in G3_CELLS:
        t = cell_arm_table("pi", c, 3)
        if t is None:
            md(f"*{c}: no P-acc results yet.*")
            continue
        md(f"### {c} ({t['n_seeds']} seeds; R^2_O = {t['r2_oracle']:.2f}%)")
        arms = ["trained", "rr_learned", "hh_binned_nug"] + [a for a in PI_ARMS + EXPL_ARMS if a in t["arms"]] + ["rr_exact*", "oracle_kernel*", "oracle*"]
        rows = arm_rows(t, arms)
        S = single_stats(t)
        rows.append(["hh_single_1..20 (pooled)", f"mean {np.mean([t['arms'][f'hh_single_{k}']['r2'][s] for s in range(t['n_seeds']) for k in range(1, 21)]):.2f}",
                     f"mean {S.mean():.2f}, min {S.min():.2f}, max {S.max():.2f}, sd {S.std(ddof=1):.2f}"])
        table(["arm", "R^2 % mean (sd over seeds)", "transport share % mean (sd over seeds)"], rows)
        a = t["arms"]
        sd = {k: float(np.std(a[k]["r2"], ddof=1)) for k in ["hh_binned_nug"] + [x for x in PI_ARMS if x in a]}
        diff_rr = {k: float(np.mean(a[k]["r2"]) - np.mean(a["rr_learned"]["r2"])) for k in PI_ARMS if k in a}
        sd_expl = {k: float(np.std(a[k]["r2"], ddof=1)) for k in EXPL_ARMS if k in a}
        summary[c] = dict(sd=sd, sd_expl=sd_expl, diff_expl={k: float(np.mean(a[k]["r2"]) - np.mean(a["rr_learned"]["r2"])) for k in EXPL_ARMS if k in a}, diff_vs_rr_learned=diff_rr, minimax_N_minus_minimax=float(np.mean(a["pi_minimax_N"]["r2"]) - np.mean(a["pi_minimax"]["r2"])),
                          has_offset_and_gain=bool("offset" in t["channels"] and any(k in t["channels"] for k in ("gain", "sat", "deadzone", "affine"))), channels=t["channels"])
        JS["G3"]["cells"][c] = dict(r2_oracle=t["r2_oracle"], arms=t["arms"], hh_single_share=S.tolist(), diag=t["diag"], summary=summary[c])
    md("### G3 criteria")
    rows = []
    for c, s in summary.items():
        rows.append([c, ", ".join(f"{k} {v:.2f}" for k, v in s["sd"].items()), ", ".join(f"{k} {v:+.2f}" for k, v in s["diff_vs_rr_learned"].items()), f"{s['minimax_N_minus_minimax']:+.2f}", "yes" if s["has_offset_and_gain"] else "no"])
    table(["cell", "seed sd of R^2 (points)", "R^2 minus rr_learned", "pi_minimax_N - pi_minimax", "offset driver independent of gains"], rows)
    md("Exploratory arms (not pre-specified): seed sd of R^2 and R^2 minus rr_learned")
    table(["cell", "seed sd (pi_minimax_p, pi_centre_p, pi_centre_r)", "minus rr_learned"], [[c, ", ".join(f"{k} {v:.2f}" for k, v in s_["sd_expl"].items()), ", ".join(f"{k} {v:+.2f}" for k, v in s_["diff_expl"].items())] for c, s_ in summary.items()])
    crit = {}
    ups = [c for c in UPSTREAM_CELLS if c in summary]
    KN = ("pi_minimax", "pi_centre", "pi_lsym")
    crit["pi_within_1.5_of_rr_learned_on_upstream"] = {c: dict(summary[c]["diff_vs_rr_learned"],
                                                               passed_abs_all_four_arms=bool(all(abs(v) <= 1.5 for v in summary[c]["diff_vs_rr_learned"].values())),
                                                               passed_abs_known_N_arms=bool(all(abs(v) <= 1.5 for k, v in summary[c]["diff_vs_rr_learned"].items() if k in KN)),
                                                               passed_one_sided_known_N_arms=bool(all(v >= -1.5 for k, v in summary[c]["diff_vs_rr_learned"].items() if k in KN)),
                                                               passed_one_sided_all_four_arms=bool(all(v >= -1.5 for v in summary[c]["diff_vs_rr_learned"].values())))
                                                      for c in ups}
    crit["seed_sd_pi_not_above_hh_binned_nug"] = {c: dict(summary[c]["sd"], passed=bool(all(summary[c]["sd"][k] <= summary[c]["sd"]["hh_binned_nug"] for k in summary[c]["sd"] if k.startswith("pi_")))) for c in summary}
    crit["pi_minimax_N_below_pi_minimax_on_offset_cells"] = {c: dict(diff=summary[c]["minimax_N_minus_minimax"], passed=bool(summary[c]["minimax_N_minus_minimax"] < 0)) for c in summary if summary[c]["has_offset_and_gain"]}
    # certificate coverage (all G3 cells)
    cov, tot, per = 0, 0, {}
    cover_by_cell = {}
    for c in G3_CELLS:
        cs = cert_stats("pi", c, 3)
        if not cs:
            continue
        cc = [bool(b["arms"]["pi_minimax"]["covered"]) for x in cs for b in x["per_bin"] if b]
        per[c] = (int(sum(cc)), len(cc)); cov += sum(cc); tot += len(cc)
        JS["G3"].setdefault("cert", {})[c] = cs
    crit["fold_C_certificate_coverage"] = dict(covered=int(cov), total=int(tot), fraction=(cov / tot if tot else None), threshold=0.90, passed=bool(tot and cov / tot >= 0.90), per_cell=per)
    JS["G3"]["criteria"] = crit
    md("Criteria (spec 9.4): " + "; ".join([
        "PI arms within 1.5 points of rr_learned on upstream cells (|difference| <= 1.5, all four arms / known-N arms pi_minimax, pi_centre, pi_lsym only / one-sided 'not more than 1.5 below', all four arms): "
        + ", ".join(f"{c} {'PASS' if v['passed_abs_all_four_arms'] else 'FAIL'} / {'PASS' if v['passed_abs_known_N_arms'] else 'FAIL'} / {'PASS' if v['passed_one_sided_all_four_arms'] else 'FAIL'}" for c, v in crit["pi_within_1.5_of_rr_learned_on_upstream"].items()),
        "seed sd of pi_* not above hh_binned_nug: " + ", ".join(f"{c} {'PASS' if v['passed'] else 'FAIL'}" for c, v in crit["seed_sd_pi_not_above_hh_binned_nug"].items()),
        "pi_minimax_N below pi_minimax on offset cells: " + ", ".join(f"{c} {'PASS' if v['passed'] else 'FAIL'} ({v['diff']:+.2f})" for c, v in crit["pi_minimax_N_below_pi_minimax_on_offset_cells"].items()),
        f"fold-C certificate coverage: {cov}/{tot} = {cov / tot:.3f} (threshold 0.90) -> {'PASS' if tot and cov / tot >= 0.9 else 'FAIL'}" if tot else "certificates: none yet"]))
    md()
    md("Per-cell certificate coverage: " + ", ".join(f"{c} {a}/{b}" for c, (a, b) in per.items()))
    md()
    md("### G3, P-cert: identified intervals against measured risks (standardised units) by cell")
    rows = []
    for c in G3_CELLS:
        cs = cert_stats("pi", c, 3)
        if not cs:
            continue
        for arm in ["reuse", "blind", "pi_lsym", "pi_minimax", "pi_centre", "pi_minimax_N", "hh_lift"]:
            bins = [b["arms"][arm] for x in cs for b in x["per_bin"] if b and arm in b["arms"]]
            if bins:
                rows.append([c, arm, f"{np.mean([b['inside'] for b in bins]):.2f}", f"{np.mean([b['inside_p'] for b in bins]):.2f}", f"{np.median([(b['hi'] - b['lo']) / b['measured'] for b in bins]):.2f}",
                             f"{np.mean([b['covered_agg'] for b in bins]):.2f}", (f"{np.mean([b['covered'] for b in bins]):.2f}" if arm == "pi_minimax" else "")])
        ri = [x["reuse_identified_inside_ci"] for x in cs]
        rows.append([c, "reuse identified value inside bootstrap CI (seeds)", f"{sum(ri)}/{len(ri)}", "", "", "", ""])
    table(["cell", "arm", "inside interval (eta_n)", "inside (eta_p, exploratory)", "median width / measured", "fold-C aggregated-dual UCB covers", "per-query (7.1) UCB covers"], rows)


# ------------------------------------------------------------------------------------------------------------------ G4, G6
def g4():
    md("## G4: falsification and union of bases (spec 9.5)")
    p = f"{RAWP}/pi_g4.json"
    if not os.path.exists(p):
        md("*not run yet*"); return
    r = json.load(open(p))
    JS["G4"] = r
    md("Lack-of-fit test (the spec does not fix the statistic): primary = 2-fold (over parents) cross-validated test that the products of the union of all candidates predict the entries of rho rho^T "
       "better than the candidate's own products (paired per-parent held-out loss, one-sided t test, level 0.05). Disclosure: two other statistics were tried first and are reported in the table "
       "but not used for the decision: the cluster-robust Wald statistic with a pseudo-inverse (rejects almost every candidate; unstable, only 512 clusters for 45-93 degrees of freedom) and its conservative "
       "lambda_max version (rejects nothing). A candidate is also rejected if tau_b > eta_n(0.05). Real-cell data are privileged exact means, one bin, so the numbers are exploratory.")
    for c in ("hand_affine100", "E1_nu50_gain_iid100"):
        if c not in r:
            continue
        x = r[c]
        md(f"### {c} (privileged exact means, one bin, pooled factual marginals)")
        rows = [[k, v["q"], f"{v['tau_over_scale']:.4f}", f"{v['tau_over_eta_n']:.3f}", f"{v['eta_over_scale']:.3f}", f"{v['lam_min_T_over_scale']:.3f}", f"{v['lack_of_fit']['stat']:.2f}", f"{v['lack_of_fit']['p']:.3g}",
                 f"{v['lack_of_fit'].get('p_cons', float('nan')):.3g}", f"{v['lack_of_fit'].get('p_wald', float('nan')):.3g}", "reject" if v["rejected"] else "keep"] for k, v in x["candidates"].items()]
        table(["candidate", "q", "tau/scale", "tau/eta_n", "eta/scale", "lambda_min(T^)/scale", "lack-of-fit vs union: CV paired t (primary)", "p (primary)", "p conservative lambda_max Wald (df 93/66/45)", "p pseudo-inverse Wald (unstable, 512 clusters)", "decision (tau > eta_n or primary lack-of-fit)"], rows)
        md(f"Non-rejected: {x['non_rejected']}.")
        if "union" in x:
            u = x["union"]
            md(f"Union rule over {u['candidates']} ({u['n_queries']} queries): score {u['score_union']:.2f}; own minimax rules per candidate: "
               + ", ".join(f"{k} {v:.2f}" for k, v in u["score_own_minimax"].items()) + f"; median |L_union - L_own| {f(u['median_abs_diff_union_vs_own'], 4)}; mean worst-case risk of the union rule under each candidate: "
               + ", ".join(f"{k} {v:.3f}" for k, v in u["worst_case_risk_of_union_rule_mean"].items()))
        md("Note: the union rule is taken over all non-rejected candidates including the nested larger bases (x_x3, cubic), whose relaxed sets are very wide (eta/scale in the table); the point estimate would use the smallest non-rejected basis (x), the union is for the bounds (Prop 10).")
        p9 = x["prop9"]
        md(f"Prop 9 (basis x): lambda_min(E phi phi^T) = {p9['lam_min_features']:.4f}, g_bar = {p9['g_bar']:.3f}; identified reuse risk {p9['reuse_identified_risk']:.3f}, pi_minimax upper end at eps = 0: {p9['pi_minimax_upper_at_eps0']:.3f}; "
           f"breakdown eps*/g_bar = {f(p9['eps_star_over_gbar'], 4)} (eps* = {f(p9['eps_star'], 4)}).")
        table(["eps / g_bar", "B_eps(pi_minimax)", "B_eps(reuse)"], [[f"{c_['eps_over_gbar']:.3f}", f"{c_['B_pi_minimax']:.3f}", f"{c_['B_reuse']:.3f}"] for c_ in p9["curve"]])
    if "synth_d1" in r:
        s = r["synth_d1"]
        md("### Synthetic d = 1 gain world, candidates (1, x) and (1, |x|)")
        table(["candidate", "tau/eta_n", "lack-of-fit p", "decision"], [[k, f"{v['tau_over_eta_n']:.3f}", f"{v['lack_of_fit']['p']:.3g}", "reject" if v["rejected"] else "keep"] for k, v in s["candidates"].items()])
        table(["query (a, a')", "K_x", "K_abs", "L_union", "BLUP_x", "BLUP_abs", "worst-case risk of union rule (x / abs)", "Prop 8(3) regret lower bound"],
              [[f"({v['a']}, {v['ap']})", f"{v['K_x']:.3f}", f"{v['K_abs']:.3f}", f"{v['L_union']:.3f}", f"{v['BLUP_x']:.3f}", f"{v['BLUP_abs']:.3f}",
                f"{v['wc_union_rule']['x']:.4f} / {v['wc_union_rule']['abs']:.4f}", f"{v['regret_lower_bound']:.4f}"] for v in s["queries"].values()])
    md()


def g6():
    md("## G6: certificate coverage (spec 9.7)")
    fs = sorted(glob.glob(f"{RAWP}/pi_g6_*_n*.json"), key=lambda p: (p.split("pi_g6_")[1].rsplit("_n", 1)[0], int(p.rsplit("_n", 1)[1].split(".")[0])))
    if not fs:
        md("*not run yet*"); return
    rows, mins = [], {}
    JS["G6"] = []
    for p in fs:
        r = json.load(open(p))
        JS["G6"].append(r)
        for mode in ("known", "unknownN"):
            for rule, v in r["results"][mode].items():
                rows.append([r["world"], r["n"], mode, rule, f"{v['covered']}/{v['n']} = {v['coverage']:.3f}", f"{v['id_slack_median']:.3f}" if v["id_slack_median"] is not None else "", f"{v['sampling_slack_median']:.3f}" if v["sampling_slack_median"] is not None else ""])
                mins.setdefault(mode, []).append((v["coverage"], r["world"], r["n"], rule))
    table(["world", "n", "mode", "rule", "coverage (nominal 0.95)", "identification slack (median)", "sampling slack (median)"], rows)
    for mode, l in mins.items():
        worst = min(l)
        md(f"* {mode}: lowest coverage {worst[0]:.3f} ({worst[1]}, n = {worst[2]}, {worst[3]}); cells below 0.93: {sum(1 for x in l if x[0] < 0.93)} of {len(l)} -> criterion (coverage >= 0.93 in every cell) **{'PASS' if worst[0] >= 0.93 else 'FAIL'}**")
        nm = [x for x in l if x[3] != "minimax"]
        md(f"  * excluding the plug-in minimax rule (whose risk is point-identified in these worlds): lowest coverage {min(nm)[0]:.3f} ({min(nm)[1]}, n = {min(nm)[2]}, {min(nm)[3]}); cells below 0.93: {sum(1 for x in nm if x[0] < 0.93)} of {len(nm)}; "
           f"plug-in minimax only: mean coverage {np.mean([x[0] for x in l if x[3] == 'minimax']):.3f} over {sum(1 for x in l if x[3] == 'minimax')} cells (500 replications: binomial sd 0.010 at 0.95)")
        JS.setdefault("G6_summary", {})[mode] = dict(min_coverage=worst[0], worst=worst[1:], n_below_93=sum(1 for x in l if x[0] < 0.93), n_cells=len(l))
    md()



def notes():
    md("## Differences from the expectations stated in THEORY_v2.md (computed from the numbers above)")
    try:
        g1_ = JS["G1"]
        md("* G1 expectation 'minimax = centre = oracle where the set is a point' (channel_syn2, misalignment worlds): with Algorithm 1's eta the plug-in minimax rule is below the oracle by "
           + ", ".join(f"{w} {np.mean(g1_[w]['measured_r2']['pi_minimax']) - np.mean(g1_[w]['measured_r2']['oracle']):.1f}" for w in ("channel_syn2", "misalign_only", "misalign_offset") if w in g1_)
           + " R^2 points; `pi_centre` and the small-eta minimax are within "
           + f"{max(abs(np.mean(g1_[w]['measured_r2']['pi_centre']) - np.mean(g1_[w]['measured_r2']['oracle'])) for w in ('channel_syn2', 'misalign_only', 'misalign_offset') if w in g1_):.1f} / "
           + f"{max(abs(np.mean(g1_[w]['measured_r2']['pi_minimax_s']) - np.mean(g1_[w]['measured_r2']['oracle'])) for w in ('channel_syn2', 'misalign_only', 'misalign_offset') if w in g1_):.1f} points of it.")
    except Exception as e:
        md(f"* G1 note unavailable ({e!r})")
    try:
        parts = []
        for c, v in JS["G2"].items():
            b = v.get("b1")
            if b:
                hh = np.mean(b["score"]["lifts"])
                parts.append(f"{c}: pi_minimax {b['score']['pi_minimax'] - hh:+.1f}, pi_centre {b['score']['pi_centre'] - hh:+.1f}, width {b['rel_width']:.2f} (eta_n) / {b['rel_width_p']:.2f} (eta_p)")
        md("* G2 expectation 'sets narrow (relative width < 0.1), PI rules within 1 point of HH': the sets are narrow only with the pilot's small eta; with eta_n(0.05) they are 0.2-1.2 wide (1 bin) and 0.6-3.2 (8 bins). Score minus HH single-lift mean (1 bin, eta_n): " + "; ".join(parts) + ".")
    except Exception as e:
        md(f"* G2 note unavailable ({e!r})")
    try:
        S = JS["G5"]["S"]
        md("* G5: pre-specified criteria passed: " + ", ".join(k for k, v in JS["G5"]["summary"].items() if v) + "; failed: " + ", ".join(k for k, v in JS["G5"]["summary"].items() if not v)
           + ". The pilot values were obtained with exact means, one bin and a small relaxation. In the full protocol `pi_minimax` is "
           + ", ".join(f"{c} {np.mean(JS['G5']['cells'][c]['arms']['pi_centre']['share']) - np.mean(JS['G5']['cells'][c]['arms']['pi_minimax']['share']):.1f}" for c in JS["G5"]["cells"])
           + " transport-share points below `pi_centre` (relaxation eta_n; this moves S3), and `pi_centre` is above the mean single restart by "
           + ", ".join(f"{c} {S['S4'][c]['value']:+.1f}" for c in S["S4"]) + " (S4 band [-3, +4]; pilot +1.1, +2.1, +0.9, -1.1).")
    except Exception as e:
        md(f"* G5 note unavailable ({e!r})")
    md()

def unit_tests(run):
    md("## cwk/pid.py unit tests (spec 9.1)")
    if not run:
        md("*skipped*"); return
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_pid.py"], cwd="/home/user/world_models", capture_output=True, text=True)
    last = [l for l in r.stdout.strip().splitlines() if l.strip()][-1]
    md(f"`python3 -m pytest -q tests/test_pid.py`: {last}")
    JS["unit_tests"] = dict(returncode=r.returncode, summary=last)
    md()


if __name__ == "__main__":
    run_tests = "--no-tests" not in sys.argv
    md("# PI: partial identification of the cross-action kernel, experiments G1-G6")
    md()
    md(f"Generated by `experiments/paper_pireport.py` on {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}. Specification: `internal/THEORY_v2.md` at commit 0b5453f, section 9. "
       "Code: `cwk/pid.py`, `cwk/pi_arms.py`, `experiments/paper_pi_*.py`. Raw files: `results/paper/raw/pi_*`, `g5_*`, `g5cert_*`, `picert_*`. "
       "Arms marked * are exploratory additions, not part of the specification; all other arms, cells, sizes and criteria are as frozen in the specification.")
    md()
    md("Implementation notes: the relaxation eta of Algorithm 1 is eta_b = max(1.05 tau_b, eta_n(0.05)), eta_n(delta) = sqrt(chi2_{m, 1-delta} lambda_max(Sigma^) / n) with the episode-clustered sandwich "
       "covariance of the moment-regression coefficients in the Frobenius geometry of T (m = number of free coefficients); known N = 0 (simulators), unknown-N arm `pi_minimax_N` per Prop 2; "
       "eta is floored at 1e-8; Clarabel with SCS fallback.")
    md()
    md("Reproduce / resume (all runs are cached per (cell, seed, arm); start at most 3 heavy workers with OMP_NUM_THREADS=1 MKL_NUM_THREADS=1): "
       "`python3 -m pytest -q tests/test_pid.py`; `python3 experiments/paper_pi_g1.py`, `paper_pi_g2.py`, `paper_pi_g4.py`, `paper_pi_g6.py`; G5 and G3: `python3 experiments/paper_piqueue.py` "
       "(start 3 workers; after an interruption first `python3 experiments/paper_piqueue.py --release-stale` while no worker runs); report: `python3 experiments/paper_pireport.py`. "
       "Raw-file names of the pipeline arms follow the world name (e.g. MIS_E2o -> MIS_E2o_tanh_iid100).")
    md()
    unit_tests(run_tests)
    for fn in (g1, g2, g4, g6, g5, g3, notes):
        try:
            fn()
        except Exception as e:                        # keep the report producing partial output
            import traceback
            md(f"**{fn.__name__} failed while reporting: {e!r}**")
            md("```\n" + traceback.format_exc() + "\n```")
    open(OUT_MD, "w").write("\n".join(MD) + "\n")

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return clean(o.tolist())
        return o
    json.dump(clean(JS), open(OUT_JSON, "w"), indent=1)
    print(f"wrote {OUT_MD} and {OUT_JSON}")
