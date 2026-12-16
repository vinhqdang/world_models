"""Step 0c (review S-10): tracker-noise sweep for the classical gauge. For k in {1, 3, 10}, the tracked centroids and
radii of every v2 E1 test clip are perturbed so that the centroid error (per axis, measured against the true projection
per condition) is k times the measured one, and the radius error is k times the measured one; the gauge is then
re-estimated with the frozen estimator. Writes caches v2gravN<k>_<cond>.npz (used by eval2.py with a scene override)
and results2/noise_sweep.json (gauge error and flag rate per condition and k).
Usage: python noise_sweep.py"""
import os, json
import numpy as np
from data2 import OUT, CONDS, C0, K, T_FALLBACK
from data_g2 import gauge_with_fallback
from train2 import RES2

KS = (1, 3, 10)


def main():
    rng = np.random.default_rng(4242)
    out = {}
    for cond in list(CONDS) + ["val"]:
        d = dict(np.load(f"{OUT}/v2grav_{cond}.npz"))
        res0 = d["cen"] - d["xy"]
        sd0 = float(np.sqrt(np.mean(res0[:, C0:C0 + K] ** 2)))          # per-axis centroid error at k = 1 (px)
        rr = d["radtrk"] / d["r_px"][:, None] - 1
        for k in KS:
            e = dict(d)
            if k > 1:
                add = sd0 * np.sqrt(k ** 2 - 1)
                e["cen"] = (d["cen"] + rng.normal(0, add, d["cen"].shape)).astype(np.float32)
                e["radtrk"] = (d["r_px"][:, None] * (1 + k * rr)).astype(np.float32)
                sl = slice(C0, C0 + K)
                r, T, ok = gauge_with_fallback(e["cen"][:, sl], e["actpx"][:, sl], e["radtrk"][:, sl], T_FALLBACK)
                e["rad"], e["T_hat"], e["gauge_ok"] = r.astype(np.float32), T.astype(np.float32), ok
                np.savez(f"{OUT}/v2gravN{k}_{cond}.npz", **e)
            dT = np.abs(e["T_hat"] / e["T"] - 1)
            ok = e["gauge_ok"].astype(bool)
            out[f"{cond}|k{k}"] = dict(track_sd_px=sd0 * k, gauge_ok=float(ok.mean()),
                                       median_dT=float(np.median(dT[ok])), p90_dT=float(np.quantile(dT[ok], 0.9)),
                                       median_dT_all=float(np.median(dT)),
                                       median_dr=float(np.median(np.abs(e["rad"] / e["r_px"] - 1))))
            print(cond, k, {kk: round(v, 4) for kk, v in out[f"{cond}|k{k}"].items()}, flush=True)
    os.makedirs(RES2, exist_ok=True)
    json.dump(out, open(os.path.join(RES2, "noise_sweep.json"), "w"), indent=1)




def v2_caches():
    """Same perturbed clips, gauge re-estimated with the v2 estimator (gauge2.estimate_gauge_v2): caches
    v2gravG<k>_<cond>.npz (k = 1, 3, 10) and results2/noise_sweep_v2.json."""
    from gauge2 import gauge_v2_with_fallback
    out = {}
    for cond in list(CONDS) + ["val"]:
        for k in KS:
            e = dict(np.load(f"{OUT}/v2grav_{cond}.npz" if k == 1 else f"{OUT}/v2gravN{k}_{cond}.npz"))
            sl = slice(C0, C0 + K)
            r, T, ok = gauge_v2_with_fallback(e["cen"][:, sl], e["actpx"][:, sl], e["radtrk"][:, sl], e["box"], T_FALLBACK)
            e["rad"], e["T_hat"], e["gauge_ok"] = r.astype(np.float32), T.astype(np.float32), ok
            np.savez(f"{OUT}/v2gravG{k}_{cond}.npz", **e)
            dT = np.abs(T / e["T"] - 1)
            out[f"{cond}|k{k}"] = dict(gauge_ok=float(ok.mean()), median_dT=float(np.median(dT[ok])),
                                       p90_dT=float(np.quantile(dT[ok], 0.9)), median_dT_all=float(np.median(dT)))
            print("v2", cond, k, {kk: round(v, 4) for kk, v in out[f"{cond}|k{k}"].items()}, flush=True)
    json.dump(out, open(os.path.join(RES2, "noise_sweep_v2.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
    v2_caches()
