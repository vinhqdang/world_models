"""Post-hoc diagnostics (NOT used by any criterion): where does the width of the ISR set come from? Writes results/kill/diagnostics.json."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_eval as RE
from isr import config as C, data, isr as I

meta = RE.load_meta()
out = {}
for s in C.SEEDS:
    z = RE.isr_chunks(s)
    lib = dict(z=z["lib_z"], b=z["lib_b"], theta=z["lib_theta"])
    d_ = data.load("des", ["ctx_flag"]); c_ = data.load("cal", ["ctx_flag", "qry_y"])
    des = I.Design(lib, z["des_L"], z["des_anchor"], d_["ctx_flag"].astype(int), n_cal=C.SPLITS["cal"]["n"])
    cal = I.Calibrator(des, z["cal_L"], z["cal_Y"], z["cal_anchor"], c_["ctx_flag"].astype(int), c_["qry_y"].astype(float))
    r = cal.predict(z["te_P0_L"], z["te_P0_Y"], meta["P0"]["flag"], return_mask=True)
    Y = z["te_P0_Y"]; m = r["mask"]
    spread = np.array([Y[i][m[i]].max() - Y[i][m[i]].min() for i in range(len(Y))])
    dl = np.array([cal.delta[int(g)] for g in des.dgroup[lib["b"]]])
    dmax = np.array([dl[m[i]].max() for i in range(len(Y))])
    st = meta["P0"]["stratum"]
    rel = des._rel(z["te_P0_L"])
    sd = {}
    for k, nm in ((1, "C1"), (0, "C0")):
        sel = st == k
        sd[nm] = dict(median_width=float(np.median((r["hi"] - r["lo"])[sel])), median_yhat_spread=float(np.median(spread[sel])),
                      median_max_delta_in_set=float(np.median(dmax[sel])), median_nI=float(np.median(r["nI"][sel])),
                      median_fraction_of_library=float(np.median(r["nI"][sel]) / len(Y[0])))
    cl_counts = np.bincount(lib["b"], minlength=C.K_B).tolist()
    out[str(s)] = dict(strata=sd, delta_by_group={str(k): v for k, v in cal.delta.items()}, library_cluster_sizes=cl_counts,
                       tau={str(k): v for k, v in cal.tau.items()}, cell_counts={str(k): v for k, v in cal.counts.items()},
                       anchor_rel_score_pctl_cal={q: float(np.percentile(cal.s_cal_anchor, q)) for q in (50, 90, 95, 99)},
                       sigma2=des.sigma2, c0=des.c0,
                       anchor_readout_abs_err_cal_pctl={q: float(np.percentile(np.abs(c_["qry_y"] - z["cal_Y"][np.arange(len(z["cal_anchor"])), z["cal_anchor"]]), q)) for q in (50, 90, 95, 99)})
json.dump(out, open(os.path.join(C.RESULTS, "diagnostics.json"), "w"), indent=1)
print(json.dumps(out, indent=1)[:3500])
