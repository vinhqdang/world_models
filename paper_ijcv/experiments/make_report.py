"""Generate results/kill/KILL.md from verdict.json, kill_test.csv and the run logs (no manual numbers).
usage: python experiments/make_report.py [tag]  (operationalisations/departures text is read from results/kill/notes.md)"""
import os, sys, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from isr import config as C

TAG = sys.argv[1] if len(sys.argv) > 1 else ""


def f(x, nd=3):
    return "n/a" if x is None else (f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x))


def pf(b):
    return "PASS" if b else "FAIL"


def main():
    V = json.load(open(os.path.join(C.RESULTS, f"verdict{TAG}.json")))
    df = pd.read_csv(os.path.join(C.RESULTS, f"kill_test{TAG}.csv"))
    Ys = V["y_scale"]
    L = []
    A = L.append
    A("# Kill test for Identified-Set Rollouts (E1, 32 px) - generated report\n")
    A(f"Generated from `verdict{TAG}.json` by `experiments/make_report.py`; every number below is read from the stored results. "
      f"Y_scale = {Ys:.2f} px.\n")
    A(f"## Outcome (section 8.5 label)\n\n**{V['outcome']}**\n")
    g = V["step0"]
    A("## Step 0: scene gate\n")
    A(f"| quantity | value | required | status |\n|---|---|---|---|")
    A(f"| C1 fraction under pi | {g['frac']['C1']:.3f} | 0.35-0.65 | {pf(0.35 <= g['frac']['C1'] <= 0.65)} |")
    A(f"| C0 fraction under pi | {g['frac']['C0']:.3f} | 0.35-0.65 | {pf(0.35 <= g['frac']['C0'] <= 0.65)} |")
    A(f"| median R3 width C0 (px; n R3 = {g['r3_n']}) | {g['r3_med_C0']:.2f} ({g['r3_med_C0']/Ys:.2f} Y_scale) | >= 0.2 Y_scale | {pf(g['r3_med_C0'] >= 0.2*Ys)} |")
    A(f"| median R3 width C1 (px) | {g['r3_med_C1']:.3f} | <= 1 px | {pf(g['r3_med_C1'] <= 1.0)} |")
    A(f"| median R2 width C0 (px) | {g['r2_med_C0']:.2f} ({g['r2_med_C0']/Ys:.2f} Y_scale) | >= 0.2 Y_scale | {pf(g['r2_med_C0'] >= 0.2*Ys)} |")
    A(f"\nGate overall: **{pf(g['pass'])}**; late collisions under pi: {g['frac']['late']:.4f}.\n")
    c = V["controls"]
    A("## Step 1: controls\n")
    A("| control | numbers | required | status |\n|---|---|---|---|")
    pc = c["PC"]
    cells = ", ".join(f"{k}: LB {v['lb']:.3f}" for k, v in pc["cells"].items())
    A(f"| PC (sim-ISR R2-U) | {cells}; Delta_R2 = {pc['delta_r2']:.2f} px ({pc['delta_r2_over_Ys']:.2f} Y_scale) | all LB >= 0.85, Delta >= 0.2 Y_scale | {pf(pc['passes'])} |")
    for s in C.SEEDS:
        n1, n2 = c[f"NC1_s{s}"], c[f"NC2_s{s}"]
        A(f"| NC1 seed {s} (shuffled anchor) | Delta = {n1['delta']:.2f} px = {f(n1['delta_over_delta_r2'])} Delta_R2 | < 0.5 Delta_R2 | {pf(n1['passes'])} |")
        A(f"| NC2 seed {s} (argmin only) | C0,P0 coverage {n2['cov']:.3f}, Wilson UB {n2['ub']:.3f} (n={n2['n']}) | UB < 0.85 | {pf(n2['passes'])} |")
    A(f"\nAll controls behave as specified: **{pf(c['all_pass'])}**.\n")
    A("## Step 2: model gate\n")
    A("| seed | delta_bar (px) | / Y_scale | required | status |\n|---|---|---|---|---|")
    for s in C.SEEDS:
        m = V["model_gate"][str(s)]
        A(f"| {s} | {m['delta_bar']:.3f} | {m['delta_bar_over_Ys']:.3f} | <= 0.10 | {pf(m['passes'])} |")
    A("")
    A("## Step 3: criteria (ISR-U, each seed separately)\n")
    A("| criterion | quantity | seed 0 | seed 1 | requirement | seed 0 | seed 1 |\n|---|---|---|---|---|---|---|")
    cr = V["criteria"]
    c0, c1 = cr["0"], cr["1"]
    for cell in ["C1|P0", "C0|P0", "C1|P1", "C0|P1"]:
        A(f"| P1 validity | Wilson LB {cell} (cov, n) | {c0['P1_cells'][cell]['lb']:.3f} ({c0['P1_cells'][cell]['cov']:.3f}, {c0['P1_cells'][cell]['n']}) | "
          f"{c1['P1_cells'][cell]['lb']:.3f} ({c1['P1_cells'][cell]['cov']:.3f}, {c1['P1_cells'][cell]['n']}) | >= 0.85 | {pf(c0['P1_cells'][cell]['lb'] >= .85)} | {pf(c1['P1_cells'][cell]['lb'] >= .85)} |")
    A(f"| P1 overall | all four cells | | | | {pf(c0['P1_pass'])} | {pf(c1['P1_pass'])} |")
    A(f"| P2 efficiency | median X on C1, P0 (Y_scale units) | {c0['medX_C1']:.3f} | {c1['medX_C1']:.3f} | <= 0.30 | {pf(c0['medX_C1']<=.3)} | {pf(c1['medX_C1']<=.3)} |")
    A(f"| P2 efficiency | median Eff on C0, P0 (n={c0['n_eff']}/{c1['n_eff']}) | {c0['medEff_C0']:.3f} | {c1['medEff_C0']:.3f} | <= 1.5 | {pf(c0['medEff_C0']<=1.5)} | {pf(c1['medEff_C0']<=1.5)} |")
    A(f"| P3 separation | Delta_ISR (px) vs Delta_R2 = {c0['delta_r2']:.2f} | {c0['delta_isr']:.2f} | {c1['delta_isr']:.2f} | >= 0.5 Delta_R2 | {pf(c0['P3_pass'])} | {pf(c1['P3_pass'])} |")
    A(f"| P4 gap | ISR cov C0,P1 vs best -pi baseline ({c0['P4']['best_pi']}: {c0['P4']['best_pi_cov']:.3f}) + 0.10 | {c0['P4']['isr_cov']:.3f} | {c1['P4']['isr_cov']:.3f} | >= {c0['P4']['best_pi_cov']+0.1:.3f} | {pf(c0['P4_pass'])} | {pf(c1['P4_pass'])} |")
    A(f"| S structure | median principal angle (deg; n={c0['S']['n_angle']}/{c1['S']['n_angle']} of {c0['S']['n_eligible']} eligible) | {f(c0['S']['med_angle'],1)} | {f(c1['S']['med_angle'],1)} | <= 20 | {pf((c0['S']['med_angle'] or 999)<=20)} | {pf((c1['S']['med_angle'] or 999)<=20)} |")
    A(f"| S structure | median null-segment recovery | {f(c0['S']['med_recovery'])} | {f(c1['S']['med_recovery'])} | >= 0.7 | {pf((c0['S']['med_recovery'] or 0)>=.7)} | {pf((c1['S']['med_recovery'] or 0)>=.7)} |")
    A(f"| PASS (P1-P4) | | | | | {pf(c0['PASS'])} | {pf(c1['PASS'])} |")
    A("")
    A("### Kill conditions\n")
    A("| condition | evaluation | fires |\n|---|---|---|")
    k = V["K"]
    A(f"| K1 no gap | " + "; ".join(f"{m}: LB(C1,P1)={v['lb']['C1|P1']:.2f}, LB(C0,P1)={v['lb']['C0|P1']:.2f}, W(C1)/W(C0)={v['ratio']:.2f}" for m, v in V["K1"].items()) + f" | {k['K1']} |")
    A(f"| K2 no separation | Delta_ISR/Delta_R2 = {c0['delta_isr']/c0['delta_r2']:.2f} (seed 0), {c1['delta_isr']/c1['delta_r2']:.2f} (seed 1); fires if < 0.25 | {k['K2']} |")
    A(f"| K3 no validity | min Wilson UB over four P1 cells: " + ", ".join(f"{min(v['ub'] for v in cr[s]['P1_cells'].values()):.3f}" for s in ("0", "1")) + f"; fires if < 0.80 | {k['K3']} |")
    A("")
    A("### Anchor coverage and set sizes (ISR-U)\n")
    A("| seed | anchor coverage P0 / P1 / P3 | median |I(C)| P0 / P1 / P3 |\n|---|---|---|")
    for s in ("0", "1"):
        A(f"| {s} | " + " / ".join(f"{cr[s]['anchor_cov'][p]:.3f}" for p in ("P0", "P1", "P3")) + " | " + " / ".join(f"{cr[s]['med_nI'][p]:.0f}" for p in ("P0", "P1", "P3")) + " |")
    A("")
    A("## Step 4: flattened comparison (section 8.5)\n")
    A("| method | seed-avg Wilson LB (C1P0, C0P0, C1P1, C0P1) | coverage-matches | rho seed0 (C0P0, C0P1, C1P0) | rho seed1 | ISR wins |\n|---|---|---|---|---|---|")
    for m, v in V["flat"].items():
        lbs = ", ".join(f"{v['lbs'][k]:.3f}" for k in ["C1|P0", "C0|P0", "C1|P1", "C0|P1"])
        A(f"| {m} | {lbs} | {v['coverage_match']} | " + ", ".join(f"{x:.2f}" for x in v["rho"]["0"]["rho"]) + " | " + ", ".join(f"{x:.2f}" for x in v["rho"]["1"]["rho"]) + f" | {v['isr_wins']} |")
    A(f"\nCoverage-matching methods: {V['flat_matching'] or 'none'}. S passes (both seeds): {V['S_ok']}. PASS (both seeds): {V['PASS']}.\n")
    A("## Coverage and width tables (all methods; from kill_test.csv)\n")
    sub = df[(df.stratum.isin(["C1", "C0"])) & (df.prior.isin(["P0", "P1"])) & (df.variant.isin(["U", "pi", "oracle", "point", "raw"]))]
    piv = sub.pivot_table(index=["method", "variant"], columns=["prior", "stratum"], values=["cov", "med_w"], aggfunc="mean")
    A("Mean over seeds of coverage / median width (px); R2 is seed-independent.\n")
    A(piv.round(3).to_markdown())
    A("")
    A("## Models and timings\n")
    for s in C.SEEDS:
        for nm in (f"stage_a_seed{s}", f"isr_infer_seed{s}", f"baselines_seed{s}"):
            p = os.path.join(C.RUNS, nm + ".json")
            if os.path.exists(p):
                A(f"- `{nm}`: " + json.dumps(json.load(open(p))))
    sel = []
    for p in sorted(glob.glob(os.path.join(C.DATA, "ckpt", "*.pt"))):
        if "stageA" in p:
            continue
        import torch
        ck = torch.load(p)
        sel.append(f"{os.path.basename(p)}: des_loss {ck['des_loss']:.5g}, wall {ck['wall_s']:.0f}s, hidden {ck['hidden']}, lr {ck['lr']}")
    A("\nStage-B checkpoints (D_des loss, wall-clock per training, single thread):\n")
    for x in sel:
        A(f"- {x}")
    tot = {}
    for p_ in sorted(glob.glob(os.path.join(C.DATA, "ckpt", "*.pt"))):
        if "stageA" in p_:
            continue
        import torch as _t
        k_ = os.path.basename(p_).split("_")[0]
        tot[k_] = tot.get(k_, 0.0) + _t.load(p_)["wall_s"]
    A("\nTotal single-thread training wall-clock summed over all runs (core-hours): " + ", ".join(f"{k}: {v/3600:.2f}" for k, v in tot.items()) + f"; all Stage B: {sum(tot.values())/3600:.2f}.")
    A("ISR replay inference (ms per context, |S| = 1024, one thread, measured under CPU oversubscription): " + json.dumps({s_: {k: round(v, 0) for k, v in V["isr_info"][s_]["ms_per_context"].items()} for s_ in V["isr_info"]}))
    ora = os.path.join(C.DATA, "oracle")
    parts = []
    for f_ in sorted(glob.glob(os.path.join(ora, "r2_*.npz"))) + sorted(glob.glob(os.path.join(ora, "r3_*.npz"))):
        parts.append(f"{os.path.basename(f_)}: {float(np.load(f_)['wall_s']):.0f} s")
    A("Oracle wall-clock (single thread): " + "; ".join(parts))
    A(f"\nTotal evaluation wall time: {V['eval_wall_s']:.0f} s.\n")
    dg = os.path.join(C.RESULTS, "diagnostics.json")
    if os.path.exists(dg):
        D_ = json.load(open(dg))
        A("## Post-hoc width diagnostics (not used by any criterion; `diagnose_widths.py`)\n")
        A("| seed | stratum (P0) | median W | median spread of yhat over I(C) | median max delta in I(C) | median |I(C)| (fraction of library) |\n|---|---|---|---|---|---|")
        for s_, v_ in D_.items():
            for st_, w_ in v_["strata"].items():
                A(f"| {s_} | {st_} | {w_['median_width']:.2f} | {w_['median_yhat_spread']:.2f} | {w_['median_max_delta_in_set']:.2f} | {w_['median_nI']:.0f} ({w_['median_fraction_of_library']:.2f}) |")
        A("\nAnchor relative-score percentiles on D_cal (50/90/95/99): " + "; ".join(f"seed {s_}: " + "/".join(f"{v_['anchor_rel_score_pctl_cal'][q]:.1f}" for q in ("50", "90", "95", "99")) for s_, v_ in D_.items()) +
          ". Anchor readout |error| percentiles on D_cal (px, 50/90/95/99): " + "; ".join(f"seed {s_}: " + "/".join(f"{v_['anchor_readout_abs_err_cal_pctl'][q]:.2f}" for q in ("50", "90", "95", "99")) for s_, v_ in D_.items()) + ".\n")
    A(f"Pooling log (cells with n < 300): {V['pool_log'] or 'none'}\n")
    summ = {}
    for p_ in sorted(glob.glob(os.path.join(C.DATA, "ckpt", "*.pt"))):
        if "stageA" in p_:
            continue
        import torch as _t2
        ck_ = _t2.load(p_)
        summ[os.path.basename(p_)[:-3]] = dict(des_loss=ck_["des_loss"], wall_s=ck_["wall_s"], hidden=ck_["hidden"], lr=ck_["lr"], steps=ck_["steps"])
    json.dump(summ, open(os.path.join(C.RUNS, "models_summary.json"), "w"), indent=1)
    for s_ in V["isr_info"]:
        json.dump(V["isr_info"][s_], open(os.path.join(C.RUNS, f"isr_calibration_seed{s_}.json"), "w"), indent=1, default=str)
    notes = os.path.join(C.RESULTS, "notes.md")
    if os.path.exists(notes):
        A(open(notes).read())
    open(os.path.join(C.RESULTS, f"KILL{TAG}.md"), "w").write("\n".join(L) + "\n")
    print("wrote KILL.md")


if __name__ == "__main__":
    main()
