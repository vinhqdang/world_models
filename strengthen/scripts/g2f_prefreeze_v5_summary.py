"""Prints the v5 power-check JSON as tables. usage: python3 -I g2f_prefreeze_v5_summary.py out_v5_gonogo/g2f_prefreeze_v5.json"""
import json, sys, numpy as np
o = json.load(open(sys.argv[1]))
print("verdict", o["verdict"], "P_model", o["P_model"], "P_real", o["P_real"], "P_alt", o["P_alt"], o["verdict_alt"], "placebo", o["P_alt_placebo_q1_max"], "adoptable", o["alt_adoptable"])
B = o["partB"]
for pn, v in B["points"].items():
    print(pn, "den %.3f" % v["denominator"], {k: round(x, 1) for k, x in v["share"].items()})
i = B["info"]; print("info", {k: i[k] for k in ("n_env","n_plots","n_hybrids","n_pairs","L_sr","L_q1","models")})
print("B5 oracle block traces", np.round(i["G_oracle_B5_block_traces"], 3).tolist()); print("rich diag traces", np.round(i["G_rich_diag_block_traces"], 3).tolist())
C = o["partC"]; print("ker dims", C["ker_dims"], "r", C["r_vals"], "mm fail pairs", C["minimax_fail_pairs"], "sec/study", np.round(C["seconds_per_study"]).tolist())
for m, R in C["modes"].items():
    print("==", m, "frac", R["frac"])
    S = R["studies"]
    def q(f): v = np.array([f(s) for s in S]); return "%.2f [%.2f, %.2f]" % (np.median(v), v.min(), v.max())
    for k in ("pi_un","pi_un_1m","kn_lid","shrunk_reuse","pi_un_q1","oracle"):
        print("  mean share", k, q(lambda s: s["mean_share"][k]), " sd", q(lambda s: s["fold_share_sd"][k]))
    for k in ("mean_gain_sr","mean_gain_oracle_sr","mean_gain_1m","mean_gain_q1"): print("  ", k, q(lambda s: s[k]))
    for k in ("shrunk_reuse","pi_un_q1","pi_un_1m"): print("   folds beat", k, q(lambda s: s["folds_beat"][k]))
    for k in ("sr","blind","ni","q1","1m","ni_q1","blind_q1"): print("   p", k, q(lambda s: s["p"][k]))
    print("   folds guar", q(lambda s: s["folds_guar"]["pi_un"]), "q1", q(lambda s: s["folds_guar"]["pi_un_q1"]))
    s0 = R["study0_unresampled"]; print("  study0", {k: s0[k] for k in ("G_primary","G_alt","G_alt_placebo_q1","mean_gain_sr","mean_gain_oracle_sr","folds_beat","p")})
