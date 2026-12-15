"""Frozen evaluation script: computes ISR / R2 / control predictions from stored arrays, then Steps 0-4 of DESIGN.md section 8
mechanically. Writes results/kill/{kill_test.csv, kill_controls.csv, verdict.json}. usage: python experiments/run_eval.py [tag]"""
import os, sys, json, glob, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from isr import config as C, data, isr as I, oracle, priors, evaluation as EV
from isr.conformal import wilson

TAG = sys.argv[1] if len(sys.argv) > 1 else ""
OR = os.path.join(C.DATA, "oracle")


def load_meta():
    meta = {}
    for p, sp in C.TEST_PRIORS.items():
        d = data.load(sp, ["theta", "ctx_flag", "ctx_coll", "ctx_nmov", "qry_y"])
        meta[p] = dict(y=d["qry_y"].astype(np.float64), stratum=data.stratum(d["ctx_coll"]), flag=d["ctx_flag"].astype(int),
                       theta=d["theta"], nmov=d["ctx_nmov"], coll=d["ctx_coll"])
    return meta


CHUNKS = {"des": ["des"], "cal": ["cal:0:1500", "cal:1500:3000"], "te_P0": ["te_P0"], "te_P1": ["te_P1"], "te_P3": ["te_P3"]}


def isr_chunks(seed):
    """Assemble the per-chunk replay files of run_isr.py into the dict layout used below."""
    z = {}
    first = True
    for sp, parts in CHUNKS.items():
        zz = [np.load(os.path.join(C.DATA, f"isr_seed{seed}_{p.replace(':', '_')}.npz")) for p in parts]
        if first:
            for k in ("cfg", "des_loss", "lib_phi", "lib_z", "lib_b", "lib_theta"):
                z[k] = zz[0][k]
            first = False
        z[f"{sp}_L"] = np.concatenate([q["L"] for q in zz]); z[f"{sp}_Y"] = np.concatenate([q["Y"] for q in zz])
        z[f"{sp}_anchor"] = np.concatenate([q["anchor"] for q in zz]); z[f"{sp}_phi"] = np.concatenate([q["phi"] for q in zz])
        z[f"{sp}_s"] = float(np.mean([q["s_per_ctx"] for q in zz]))
    return z


def isr_predictions(seed, preds, extras, meta):
    z = isr_chunks(seed)
    lib = dict(z=z["lib_z"], b=z["lib_b"], theta=z["lib_theta"])
    d_ = data.load("des", ["ctx_flag", "qry_y"]); c_ = data.load("cal", ["ctx_flag", "qry_y"])
    des = I.Design(lib, z["des_L"], z["des_anchor"], d_["ctx_flag"].astype(int), n_cal=C.SPLITS["cal"]["n"])
    cal = I.Calibrator(des, z["cal_L"], z["cal_Y"], z["cal_anchor"], c_["ctx_flag"].astype(int), c_["qry_y"].astype(np.float64))
    perm = np.random.default_rng(seed).permutation(len(z["cal_anchor"]))
    nc1 = I.Calibrator(des, z["cal_L"], z["cal_Y"], z["cal_anchor"], c_["ctx_flag"].astype(int), c_["qry_y"].astype(np.float64),
                       anchor_override=z["cal_anchor"][perm])
    info = dict(ms_per_context={sp: 1e3 * z[f"{sp}_s"] for sp in CHUNKS}, sigma2=des.sigma2, c0=des.c0, med=des.med, merge_log=[str(m) for m in des.merge_log], delta=cal.delta,
                delta_bar=cal.delta_bar, n_cells=len(cal.tau), tau={str(k): v for k, v in cal.tau.items()},
                counts={str(k): v for k, v in cal.counts.items()}, dgroup=des.dgroup.tolist(), cfg=int(z["cfg"]), des_loss=float(z["des_loss"]),
                delta_bar_nc1=nc1.delta_bar)
    mask0 = None
    for p, sp in C.TEST_PRIORS.items():
        L, Y, a = z[f"{sp}_L"], z[f"{sp}_Y"], z[f"{sp}_anchor"]
        fl = meta[p]["flag"]
        r = cal.predict(L, Y, fl, return_mask=(p == "P0"))
        preds[("ISR", "U", seed, p)] = (r["lo"], r["hi"]); extras[("ISR", seed, p, "nI")] = r["nI"]
        extras[("ISR", seed, p, "anchor_in")] = cal.anchor_in_set(L, a, fl)
        if p == "P0":
            mask0 = r["mask"]
        r1 = nc1.predict(L, Y, fl)
        preds[("NC1", "U", seed, p)] = (r1["lo"], r1["hi"]); extras[("NC1", seed, p, "nI")] = r1["nI"]
        r2 = cal.predict(L, Y, fl, argmin_only=True)
        preds[("NC2", "U", seed, p)] = (r2["lo"], r2["hi"])
    return info, mask0, lib["theta"]


def r2_predictions(preds, extras, meta):
    u, r, mu = oracle.grid_theta()
    km = KMeans(n_clusters=C.K_B, init="k-means++", n_init=10, random_state=0).fit(u)
    lib = dict(z=u, b=km.labels_.astype(int))
    def anchor_of(theta):
        uu = priors.to_unit(theta[:, 0], theta[:, 1])
        return np.round(uu[:, 0] * (oracle.NG - 1)).astype(int) * oracle.NG + np.round(uu[:, 1] * (oracle.NG - 1)).astype(int)
    R = {n: np.load(os.path.join(OR, f"r2_{n}.npz")) for n in ("des", "cal", "te_P0", "te_P1", "te_P3")}
    dd = data.load("des", ["ctx_flag", "theta", "qry_y"]); cc = data.load("cal", ["ctx_flag", "theta", "qry_y"])
    des = I.Design(lib, R["des"]["sse"], anchor_of(dd["theta"]), dd["ctx_flag"].astype(int), n_cal=C.SPLITS["cal"]["n"])
    cal = I.Calibrator(des, R["cal"]["sse"], R["cal"]["y"], anchor_of(cc["theta"]), cc["ctx_flag"].astype(int), cc["qry_y"].astype(np.float64))
    for p, sp in C.TEST_PRIORS.items():
        r_ = cal.predict(R[sp]["sse"], R[sp]["y"], meta[p]["flag"])
        preds[("R2", "U", -1, p)] = (r_["lo"], r_["hi"]); extras[("R2", -1, p, "nI")] = r_["nI"]
    return dict(delta_bar=cal.delta_bar, delta=cal.delta, n_cells=len(cal.tau), merge_log=[str(m) for m in des.merge_log])


def load_baselines(preds):
    seeds = []
    for s in C.SEEDS:
        f = os.path.join(C.DATA, f"baselines_seed{s}.npz")
        if not os.path.exists(f):
            continue
        seeds.append(s)
        z = np.load(f)
        for k in z.files:
            if k.endswith("|lo"):
                m, v, p, _ = k.split("|")
                preds[(m, v, s, p)] = (z[k], z[f"{m}|{v}|{p}|hi"])
    return seeds


def main():
    t0 = time.time()
    meta = load_meta()
    Ys = json.load(open(os.path.join(C.RUNS, "y_scale.json")))["y_scale"]
    preds, extras = {}, {}
    V = dict(y_scale=Ys, tag=TAG)
    infos, masks, lib_thetas = {}, {}, {}
    for s in C.SEEDS:
        infos[s], masks[s], lib_thetas[s] = isr_predictions(s, preds, extras, meta)
    V["isr_info"] = infos
    V["r2_info"] = r2_predictions(preds, extras, meta)
    bseeds = load_baselines(preds)
    V["baseline_seeds"] = bseeds
    # evaluator with 4-tuple keys (method, variant, seed) + prior
    ev = EV.Evaluator(meta, preds, Ys)
    R2 = ("R2", "U", -1)

    # ---------------- rows
    rows = []
    keys = sorted({k[:3] for k in preds}, key=str)
    for key in keys:
        for p in ("P0", "P1", "P3"):
            if key + (p,) not in preds:
                continue
            for st in ("C1", "C0", "late"):
                c = ev.stat(key, p, st, allow_pool=False)
                if c["n"]:
                    rows.append(dict(method=key[0], variant=key[1], seed=key[2], prior=p, stratum=st, **c))
            m = np.ones(len(meta[p]["y"]), bool)
            c = EV.cell_stats(meta[p]["y"], *ev.get(key, p), m)
            rows.append(dict(method=key[0], variant=key[1], seed=key[2], prior=p, stratum="all", **c))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(C.RESULTS, f"kill_test{TAG}.csv"), index=False)

    # ---------------- Step 0: scene gate
    P0 = meta["P0"]
    frac = {"C1": float((P0["stratum"] == 1).mean()), "C0": float((P0["stratum"] == 0).mean()), "late": float((P0["stratum"] == -1).mean())}
    r3 = [np.load(f) for f in sorted(glob.glob(os.path.join(OR, "r3_*.npz")), key=lambda f: int(os.path.basename(f).split("_")[1]))]
    u3 = np.concatenate([z["u"] for z in r3]); y3 = np.concatenate([z["y"] for z in r3])
    offs = [0]
    for z in r3:
        offs += list(z["offs"][1:] + offs[-1])
    offs = np.array(offs)
    n3 = len(offs) - 1
    w3 = np.array([y3[offs[i]:offs[i + 1]].max() - y3[offs[i]:offs[i + 1]].min() for i in range(n3)])
    st3 = P0["stratum"][:n3]
    wR2_0, _ = EV.widths(ev, R2, "P0", "C0")
    g = dict(frac=frac, r3_n=int(n3), r3_med_C0=float(np.median(w3[st3 == 0])), r3_med_C1=float(np.median(w3[st3 == 1])),
             r2_med_C0=float(np.median(wR2_0)))
    g["pass"] = bool(0.35 <= frac["C1"] <= 0.65 and 0.35 <= frac["C0"] <= 0.65 and g["r3_med_C0"] >= 0.2 * Ys and g["r3_med_C1"] <= 1.0
                     and g["r2_med_C0"] >= 0.2 * Ys)
    V["step0"] = g

    # ---------------- Step 1: controls
    ctrl = {}
    cells = {f"{s}|{p}": ev.stat(R2, p, s) for p in ("P0", "P1") for s in ("C1", "C0")}
    wR1, _ = EV.widths(ev, R2, "P0", "C1"); wR0, _ = EV.widths(ev, R2, "P0", "C0")
    dR2 = float(np.median(wR0) - np.median(wR1))
    ctrl["PC"] = dict(cells=cells, delta_r2=dR2, delta_r2_over_Ys=dR2 / Ys,
                      passes=bool(all(c["lb"] >= C.WILSON_VALID for c in cells.values()) and dR2 >= 0.2 * Ys))
    for s in C.SEEDS:
        k1 = ("NC1", "U", s)
        w0, _ = EV.widths(ev, k1, "P0", "C0"); w1, _ = EV.widths(ev, k1, "P0", "C1")
        d1 = float(np.median(w0) - np.median(w1))
        c2 = ev.stat(("NC2", "U", s), "P0", "C0")
        ctrl[f"NC1_s{s}"] = dict(delta=d1, delta_over_delta_r2=d1 / dR2 if dR2 else None, passes=bool(d1 < 0.5 * dR2))
        ctrl[f"NC2_s{s}"] = dict(cov=c2["cov"], ub=c2["ub"], lb=c2["lb"], n=c2["n"], passes=bool(c2["ub"] < 0.85))
    ctrl["all_pass"] = bool(ctrl["PC"]["passes"] and all(v["passes"] for k, v in ctrl.items() if k.startswith("NC")))
    V["controls"] = ctrl
    pd.DataFrame([dict(control=k, **{kk: (vv if not isinstance(vv, dict) else json.dumps(vv)) for kk, vv in v.items()}) for k, v in ctrl.items() if isinstance(v, dict)]).to_csv(
        os.path.join(C.RESULTS, f"kill_controls{TAG}.csv"), index=False)

    # ---------------- Step 2: model gate
    mg = {s: dict(delta_bar=infos[s]["delta_bar"], delta_bar_over_Ys=infos[s]["delta_bar"] / Ys, passes=bool(infos[s]["delta_bar"] <= C.GATE_DELTA * Ys)) for s in C.SEEDS}
    V["model_gate"] = mg
    V["model_gate"]["all_pass"] = all(mg[s]["passes"] for s in C.SEEDS)

    # ---------------- Step 3: criteria
    crit = {}
    for s in C.SEEDS:
        crit[s] = EV.p_criteria(ev, ("ISR", "U", s), R2, Ys)
    def savg(method, var, p, st, field):
        return float(np.mean([ev.stat((method, var, s), p, st)[field] for s in bseeds]))
    for s in C.SEEDS:
        c0p1 = ev.stat(("ISR", "U", s), "P1", "C0")["cov"]
        vals = {m: savg(m, "pi", "P1", "C0", "cov") for m in EV.PI_SET}
        mbest = max(vals, key=vals.get)
        crit[s]["P4"] = dict(isr_cov=c0p1, best_pi=mbest, best_pi_cov=vals[mbest], all_pi=vals)
        crit[s]["P4_pass"] = bool(c0p1 >= vals[mbest] + 0.10)
        st = EV.structure_metrics(lib_thetas[s], masks[s], P0["theta"], np.load(os.path.join(OR, "fisher_te_P0.npz"))["F"], P0["stratum"], P0["nmov"], (u3, offs))
        ok = st["eligible"]
        fin = np.isfinite(st["angle"])
        crit[s]["S"] = dict(n_eligible=int(ok.sum()), n_angle=int(fin.sum()), med_angle=float(np.nanmedian(st["angle"])) if fin.any() else None,
                            med_recovery=float(np.nanmedian(st["recovery"][ok])) if ok.any() else None)
        crit[s]["S_pass"] = bool(fin.any() and crit[s]["S"]["med_angle"] <= 20 and crit[s]["S"]["med_recovery"] >= 0.7)
        crit[s]["anchor_cov"] = {p: float(extras[("ISR", s, p, "anchor_in")].mean()) for p in ("P0", "P1", "P3")}
        crit[s]["med_nI"] = {p: float(np.median(extras[("ISR", s, p, "nI")])) for p in ("P0", "P1", "P3")}
        crit[s]["PASS"] = bool(crit[s]["P1_pass"] and crit[s]["P2_pass"] and crit[s]["P3_pass"] and crit[s]["P4_pass"])
    V["criteria"] = crit
    V["pool_log"] = [str(x) for x in ev.pool_log]

    # ---------------- K1
    k1 = {}
    for m in EV.PI_SET:
        lbs = {f"{st}|P1": savg(m, "pi", "P1", st, "lb") for st in ("C1", "C0")}
        ratios = []
        for s in bseeds:
            w1, _ = EV.widths(ev, (m, "pi", s), "P0", "C1"); w0, _ = EV.widths(ev, (m, "pi", s), "P0", "C0")
            ratios.append(np.median(w1) / np.median(w0))
        r = float(np.mean(ratios))
        k1[m] = dict(lb=lbs, ratio=r, fires=bool(all(v >= C.WILSON_KILL for v in lbs.values()) and r <= 0.5))
    V["K1"] = k1
    K1 = any(v["fires"] for v in k1.values())
    K2 = any(crit[s]["K2_fire"] for s in C.SEEDS)
    K3 = any(crit[s]["K3_fire"] for s in C.SEEDS)
    V["K"] = dict(K1=K1, K2=K2, K3=K3)

    # ---------------- Step 4: flattened comparison
    flat = {}
    for (m, var) in EV.FLAT_SET:
        lbs = {f"{st}|{p}": savg(m, var, p, st, "lb") for p in ("P0", "P1") for st in ("C1", "C0")}
        match = all(v >= C.WILSON_VALID for v in lbs.values())
        rho = {}
        for s in C.SEEDS:
            rr = []
            for p, st in (("P0", "C0"), ("P1", "C0"), ("P0", "C1")):
                rr.append(ev.stat(("ISR", "U", s), p, st)["mean_is"] / savg(m, var, p, st, "mean_is"))
            rho[s] = dict(rho=rr, wins=bool(max(rr) <= 1.05 and min(rr) <= 0.85))
        flat[f"{m}-{var}"] = dict(lbs=lbs, coverage_match=bool(match), rho=rho, isr_wins=bool(all(rho[s]["wins"] for s in C.SEEDS)))
    V["flat"] = flat
    matching = [k for k, v in flat.items() if v["coverage_match"]]
    V["flat_matching"] = matching
    S_ok = all(crit[s]["S_pass"] for s in C.SEEDS)
    PASS = all(crit[s]["PASS"] for s in C.SEEDS)
    V["PASS"], V["S_ok"] = bool(PASS), bool(S_ok)

    # ---------------- decision procedure (8.1-8.5)
    if not g["pass"]:
        out = "STEP0-GATE-FAILED (code bug presumed; not a kill)"
    elif not ctrl["all_pass"]:
        out = "CONTROLS-MISBEHAVE (pipeline bug; no kill)"
    elif not V["model_gate"]["all_pass"]:
        out = "INCONCLUSIVE-MODEL-GATE (not a kill)"
    elif K1:
        out = "KILL-K1 (no gap: a pi-calibrated baseline already works)"
    elif K2:
        out = "KILL-K2 (no separation)"
    elif K3:
        out = "KILL-K3 (no validity)"
    elif not PASS:
        out = "INCONCLUSIVE-BAND (no K fires, PASS fails)"
    else:
        wins_all = all(flat[k]["isr_wins"] for k in matching)
        if not matching:
            out = "O-full" if S_ok else "PASS-no-coverage-match-S-fails (full claim minus structure)"
        elif wins_all and S_ok:
            out = "O-R1"
        elif S_ok:
            out = "O-R2"
        else:
            out = "O-kill-flat"
    V["outcome"] = out
    V["eval_wall_s"] = time.time() - t0
    json.dump(V, open(os.path.join(C.RESULTS, f"verdict{TAG}.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("OUTCOME:", out)


PI = None
if __name__ == "__main__":
    main()
