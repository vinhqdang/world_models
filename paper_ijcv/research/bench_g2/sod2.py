"""SOD v2 (review B-2, S-11): similarity-orbit defect on *test-camera* clips through the label-free canonicalising
transform, the zoo-level ranking test P5', and the sandwich check.

For a clip C with estimated gauge (r_hat, T_hat) the canonicalising transform is T_C = zoom a = 3.7 / r_hat about the canvas
centre, then stride b = 2 if T_hat > 3.5 frames (else 1) -- the same pre-fixed rule as TTS-z. It moves every test clip
into the training range of the gauge (except F-, which needs a finer time base than the clip has; F- is excluded).
Noise re-injection (S-11): when a < 1 the transformed context gets extra Gaussian noise so that its per-axis tracker noise
matches the measured noise of a camera with radius a r_hat (law sd(r) measured in noise_sweep.json); for a > 1 the noise
cannot be removed and the limit is stated.
    SOD(M; C) = RMS_j || T_C^{-1}[M(T_C C)]_j - M(C)_{matched j} || / r_hat(C)          (label-free)
    e(T_C C), e(C) on the matched frames (label-based; sandwich check |e(TC)-e(C)| <= SOD <= e(TC)+e(C))
Per model: SOD_m = mean over c in {Z-, Z+, F+, L-, L+} of the median SOD; X_m = mean over the same c of the paired
excess median_i(e_i - e_i(R-sim)); E_val = median ID validation error.
P5'(i)  Spearman(SOD_m, X_m) >= 0.6;  (ii) partial Spearman(SOD_m, X_m | E_val) >= 0.3 with a 90% block-bootstrap
(resampling methods) lower bound > 0. K3: (i) < 0.4. Also reported: Spearman(E_val, X_m), the gap version, and (i) within
the models that are not equivariant by construction.
Usage: python sod2.py run PATTERN     (writes results2/sod/<ckpt>.json)
       python sod2.py zoo             (writes results2/sod_zoo.json)"""
import os, sys, glob, json
import numpy as np
import torch
from scipy.stats import spearmanr, rankdata
import box2d as B
from ev2 import load_test, load_net, transformed_predict, CONDS, K, RES2
from train2 import METHODS

SODDIR = os.path.join(RES2, "sod")
SOD_CONDS = ("Z-", "Z+", "F+", "L-", "L+")
N_SOD = 300
EQUIV = ("pi", "O", "A3", "B5", "B4")          # camera-equivariant by construction


def noise_law():
    ns = json.load(open(os.path.join(RES2, "noise_sweep.json")))
    pts = sorted({(round(float(np.load(f"{os.path.dirname(RES2)}/cache/v2grav_{c}.npz")["r_px"][0]), 3),
                   ns[f"{c}|k1"]["track_sd_px"]) for c in CONDS})
    lr = np.log([p[0] for p in pts]); ls = np.log([p[1] for p in pts])
    A = np.polyfit(lr, ls, 1)
    return lambda r: np.exp(np.polyval(A, np.log(r)))


def sod_model(path, rng, sdlaw):
    name = os.path.basename(path)[:-3]
    method = name.split("_")[1]
    kind = METHODS[method][0]
    net = load_net(method, path)
    out = {}
    for cond in SOD_CONDS:
        d = load_test("grav", cond)
        idx = np.arange(N_SOD)
        a = 3.7 / d["rad"][idx].astype(np.float64)
        b = np.where(d["T_hat"][idx] > 3.5, 2, 1)
        res = {"SOD": np.zeros(N_SOD), "eT": np.zeros(N_SOD), "e0": np.zeros(N_SOD)}
        p0, m0, fut0 = transformed_predict(net, kind, d, idx)
        for bb in (1, 2):
            s = np.nonzero(b == bb)[0]
            if not len(s):
                continue
            dd = d
            if True:                                # noise re-injection for a < 1 (S-11)
                dd = dict(d)
                cen = d["cen"].copy()
                for i in s:
                    if a[i] < 1:
                        r = d["rad"][i]
                        add = np.sqrt(max(sdlaw(a[i] * r) ** 2 - (a[i] * sdlaw(r)) ** 2, 0.0)) / a[i]
                        cen[i] = cen[i] + rng.normal(0, add, cen[i].shape)
                dd["cen"] = cen
            pt, mt, fut = transformed_predict(net, kind, dd, idx[s], b=bb, a_vec=a[s])
            J = pt.shape[1]
            jraw = fut - fut0[0]                            # index of the matched original future frame in p0
            inb = jraw < p0.shape[1]
            jj = np.minimum(jraw, p0.shape[1] - 1)
            ref = p0[s][:, jj]; mm = mt * m0[s][:, jj] * inb[None]
            y = d["xy"][idx[s]][:, np.clip(fut, 0, d["xy"].shape[1] - 1)]
            rh = d["rad"][idx[s]][:, None]; rt = d["r_px"][idx[s]][:, None]
            rms = lambda e, m: np.sqrt((e * m).sum(1) / np.maximum(m.sum(1), 1))
            res["SOD"][s] = rms(((pt - ref) ** 2).sum(-1) / rh ** 2, mm)
            res["eT"][s] = rms(((pt - y) ** 2).sum(-1) / rt ** 2, mm)
            res["e0"][s] = rms(((ref - y) ** 2).sum(-1) / rt ** 2, mm)
        rh_over_rt = d["rad"][idx] / d["r_px"][idx]
        # sandwich in true radii: SOD_true = SOD * r_hat / r_px
        st = res["SOD"] * rh_over_rt
        viol = np.mean((st > res["eT"] + res["e0"] + 1e-3) | (np.abs(res["eT"] - res["e0"]) > st + 1e-3))
        out[cond] = dict(SOD_median=float(np.median(res["SOD"])), SOD_mean=float(np.mean(np.minimum(res["SOD"], 100))),
                         eT_median=float(np.median(res["eT"])), e0_median=float(np.median(res["e0"])),
                         sandwich_violations=float(viol), frac_b2=float(np.mean(b == 2)))
    return name, out


def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    A = np.stack([np.ones_like(rz), rz], 1)
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def zoo():
    ref = np.load(os.path.join(RES2, "err", "ref_grav.npz"))
    rows = []
    for f in sorted(glob.glob(os.path.join(SODDIR, "*.json"))):
        name = os.path.basename(f)[:-5]
        errf = os.path.join(RES2, "err", name + ".npz")
        if not os.path.exists(errf):
            continue
        s = json.load(open(f)); e = np.load(errf)
        X = [float(np.median(e[f"{c}|std"] - ref[f"{c}|Rsim"])) for c in SOD_CONDS]
        XID = float(np.median(e["ID|std"] - ref["ID|Rsim"]))
        rows.append(dict(name=name, method=name.split("_")[1], SOD=float(np.mean([s[c]["SOD_median"] for c in SOD_CONDS])),
                         X=float(np.mean(X)), gap=float(np.mean(X) - XID), Eval=float(np.median(e["val|std"])),
                         viol=float(np.mean([s[c]["sandwich_violations"] for c in SOD_CONDS]))))
    S_ = np.array([r["SOD"] for r in rows]); X_ = np.array([r["X"] for r in rows]); E_ = np.array([r["Eval"] for r in rows])
    G_ = np.array([r["gap"] for r in rows]); meth = np.array([r["method"] for r in rows])
    res = dict(n_models=len(rows), n_methods=int(len(set(meth))),
               rho_sod_X=float(spearmanr(S_, X_)[0]), rho_val_X=float(spearmanr(E_, X_)[0]),
               rho_sod_val=float(spearmanr(S_, E_)[0]), rho_sod_gap=float(spearmanr(S_, G_)[0]),
               rho_val_gap=float(spearmanr(E_, G_)[0]), partial_sod_X_given_val=partial_spearman(S_, X_, E_),
               partial_val_X_given_sod=partial_spearman(E_, X_, S_), max_sandwich_violation=float(max(r["viol"] for r in rows)))
    ne = ~np.isin(meth, EQUIV)
    res["rho_sod_X_nonequiv"] = float(spearmanr(S_[ne], X_[ne])[0])
    res["rho_val_X_nonequiv"] = float(spearmanr(E_[ne], X_[ne])[0])
    res["partial_nonequiv"] = partial_spearman(S_[ne], X_[ne], E_[ne])
    rng = np.random.default_rng(0)
    ums = sorted(set(meth)); bs = {"rho": [], "partial": []}
    for _ in range(2000):
        pick = rng.choice(ums, len(ums), replace=True)
        ii = np.concatenate([np.nonzero(meth == m)[0] for m in pick])
        if len(set(S_[ii])) < 3:
            continue
        bs["rho"].append(spearmanr(S_[ii], X_[ii])[0]); bs["partial"].append(partial_spearman(S_[ii], X_[ii], E_[ii]))
    for k, v in bs.items():
        res[f"{k}_ci90"] = [float(np.nanquantile(v, 0.05)), float(np.nanquantile(v, 0.95))]
    res["P5_i"] = res["rho_sod_X"] >= 0.6
    res["P5_ii"] = res["partial_sod_X_given_val"] >= 0.3 and res["partial_ci90"][0] > 0
    res["K3"] = res["rho_sod_X"] < 0.4
    res["rows"] = rows
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
    json.dump(res, open(os.path.join(RES2, "sod_zoo.json"), "w"), indent=1)


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "zoo":
        zoo()
    else:
        os.makedirs(SODDIR, exist_ok=True)
        sdlaw = noise_law()
        rng = np.random.default_rng(7)
        for p in sorted(glob.glob(os.path.join(RES2, "weights", sys.argv[2]))):
            o = os.path.join(SODDIR, os.path.basename(p)[:-3] + ".json")
            if os.path.exists(o):
                continue
            name, out = sod_model(p, rng, sdlaw)
            json.dump(out, open(o, "w"), indent=1)
            print(name, {c: round(v["SOD_median"], 3) for c, v in out.items()}, flush=True)
