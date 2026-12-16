"""GO/NO-GO analysis for G3 (criteria in prereg.txt)."""
import glob, json, re
import numpy as np
from scipy.stats import spearmanr
from models import energy_score
import sim

H = sim.H


def load_oracle():
    S = np.concatenate([np.load(f"out/oracle_seed7_{s}_100.npz")["samples"] for s in (0, 100, 200)])
    S = S.reshape(S.shape[0], S.shape[1], H, 6).astype(np.float64)       # (n, 1000, H, 6)
    spread = np.sqrt(S.var(1).sum(-1))                                    # (n,H)
    te = np.load("out/test_seed7.npz"); y = te["pos"][:, sim.K:].reshape(-1, H, 6)
    es = energy_score(S.transpose(1, 0, 2, 3), y)
    return spread, es


def stats(sp, orc, valid):
    R = sp.mean(0) / orc.mean(0)
    med = np.median(sp / orc, 0)
    rho = np.array([spearmanr(sp[:, h], orc[:, h])[0] for h in range(H)])
    return dict(R=R, maxdev=float(np.abs(R[valid] - 1).max()), med=med,
                rho_valid=float(np.nanmean(rho[valid])), within=bool(np.abs(R[valid] - 1).max() <= 0.2))


def main():
    orc, orc_es = load_oracle()
    valid = orc.mean(0) >= 0.5
    rep = dict(oracle_mean=orc.mean(0).round(3).tolist(), oracle_median=np.median(orc, 0).round(3).tolist(),
               valid_from_h=int(np.argmax(valid)) + 1, uniform_box=float(np.sqrt(6) * (sim.W - 2 * sim.R) / np.sqrt(12)),
               oracle_es=orc_es.mean(0).round(3).tolist(), runs={})
    files = sorted(glob.glob("out/pred_*_s*_n*_t*.npz"))
    per = {}
    for f in files:
        tag = re.sub(r"^out/pred_|\.npz$", "", f); d = np.load(f)
        m = tag.split("_")[0] + "_" + tag.split("_n")[1]
        r = {}
        for key in ("spread", "spread_tes", "spread_tss", "jac_quant", "jac_orac"):
            if key in d:
                r[key] = stats(np.maximum(d[key], 1e-9), orc, valid)
        r["es"] = d["es"].mean(0)
        if "es_tes" in d:
            r["es_tes"] = d["es_tes"].mean(0)
        if "onestep" in d:
            r["onestep"] = float(d["onestep"])
        per.setdefault(m, []).append((tag, r, d))
    # ensembles
    for kind in ("mse", "gauss"):
        ks = [k for k in per if k.startswith(kind + "_")]
        for k in ks:
            runs = per[k]
            if len(runs) < 3:
                continue
            for leave in range(len(runs)):
                members = [x[2] for i, x in enumerate(runs) if i != leave]
                mu = np.stack([mm["mean"] for mm in members]); va = np.stack([mm["var"] for mm in members])
                sp = np.sqrt((va.mean(0) + mu.var(0)).sum(-1))
                per.setdefault("ens" + kind + "_" + k.split("_", 1)[1], []).append(
                    (f"ens{kind}_loo{leave}", {"spread": stats(sp, orc, valid)}, None))
    simb = np.load("out/pred_simbased.npz") if glob.glob("out/pred_simbased.npz") else None
    if simb is not None:
        for key in ("simnoise_boot", "simnoise_tuned", "simgauss_orac", "jac_sim_orac", "jac_sim_quant"):
            per[key] = [(key, {"spread": stats(np.maximum(simb[key], 1e-9), orc, valid)}, None)]
        rep["sigma_tuned"] = float(simb["sigma_tuned"])
    # summary
    summ = {}
    for k, runs in per.items():
        e = {}
        for key in ("spread", "spread_tes", "spread_tss", "jac_quant", "jac_orac"):
            if key in runs[0][1]:
                e[key] = dict(R_by_seed=[np.round(x[1][key]["R"], 3).tolist() for x in runs],
                              maxdev_by_seed=[round(x[1][key]["maxdev"], 3) for x in runs],
                              within20_all_seeds=all(x[1][key]["within"] for x in runs),
                              median_scene_ratio_h=[np.round(x[1][key]["med"][[0, 4, 9, 14, 19, 24, 29]], 3).tolist() for x in runs],
                              spearman_valid=[round(x[1][key]["rho_valid"], 3) for x in runs])
        if "es" in runs[0][1]:
            e["es_mean"] = [float(x[1]["es"].mean()) for x in runs]
            e["es_h"] = [np.round(x[1]["es"][[0, 9, 19, 29]], 3).tolist() for x in runs]
        if "es_tes" in runs[0][1]:
            e["es_tes_mean"] = [float(x[1]["es_tes"].mean()) for x in runs]
        if "onestep" in runs[0][1]:
            e["onestep_px"] = [x[1]["onestep"] for x in runs]
        summ[k] = e
    rep["runs"] = summ
    rep["oracle_es_mean"] = float(orc_es.mean())
    proper = [k for k in summ if k.split("_")[0] in ("mdn", "gauss", "es", "cvae", "ensgauss")]
    rep["N1_fires"] = [k for k in proper if summ[k]["spread"]["within20_all_seeds"]]
    learned = [k for k in summ if k.split("_")[0] in ("mdn", "gauss", "es", "cvae", "mse")]
    rep["N2_tuned_within"] = {k: summ[k]["spread_tes"]["within20_all_seeds"] for k in learned if "spread_tes" in summ[k]}
    rep["N2_ss_within"] = {k: summ[k]["spread_tss"]["within20_all_seeds"] for k in learned if "spread_tss" in summ[k]}
    jm = {}
    for k in summ:
        for key in ("jac_quant", "jac_orac"):
            if key in summ[k]:
                Rs = np.array(summ[k][key]["R_by_seed"])
                jm[f"{k}:{key}"] = float(np.abs(np.log2(Rs[:, valid])).max())
        if k.startswith("jac_sim"):
            Rs = np.array(summ[k]["spread"]["R_by_seed"]); jm[k] = float(np.abs(np.log2(Rs[:, valid])).max())
    rep["N3_max_abs_log2_ratio"] = jm
    json.dump(rep, open("out/gonogo.json", "w"), indent=1)
    # print compact table
    hs = [0, 2, 4, 9, 14, 19, 24, 29]
    print("valid from h =", rep["valid_from_h"], " uniform box spread", round(rep["uniform_box"], 1))
    print("oracle mean   ", np.round(orc.mean(0)[hs], 2), " oracle ES", round(rep["oracle_es_mean"], 3))
    for k in sorted(summ):
        for key in ("spread", "spread_tes", "spread_tss", "jac_quant", "jac_orac"):
            if key in summ[k]:
                for i, Rr in enumerate(summ[k][key]["R_by_seed"]):
                    print(f"{k:28s} {key:10s} s{i} R@h{[h+1 for h in hs]}", np.round(np.array(Rr)[hs], 2),
                          "maxdev", summ[k][key]["maxdev_by_seed"][i], "rho", summ[k][key]["spearman_valid"][i])
        if "es_mean" in summ[k]:
            print(f"{k:28s} ES", np.round(summ[k]["es_mean"], 3), "ES tuned", np.round(summ[k].get("es_tes_mean", []), 3))
    print("N1 fires:", rep["N1_fires"]); print("N2 tuned:", rep["N2_tuned_within"]); print("N3:", jm)


if __name__ == "__main__":
    main()
