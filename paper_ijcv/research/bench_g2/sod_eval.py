"""Similarity-orbit defect (SOD, DESIGN_G2.md 3.5) for every saved model, its label-based counterpart (error at the
transformed condition), and the sandwich check of Proposition 2. Usage: python sod_eval.py [scene]
Transforms (track level, exact): Z0.5 / Z2 (zoom about the canvas centre), S2 (stride 2), Fr (zoom 1/4 + stride 2 =
Froude lam = 1/4). SOD_cam: calibration metadata transformed with the video (camera change); SOD_sim: metadata kept
(the video is read as a different physical scene; only matters for calibrated models)."""
import os, sys, json, glob
import numpy as np
import torch
from scipy.stats import spearmanr
import box2d as B
import models_g2 as M
from data_g2 import build, gauge_with_fallback
from run_sep import batch, predict_px, RES

K = B.K_CTX
E0 = 2 * K - 2     # last context frame of the base window (so that a stride-2 context exists)


def base_set(scene, n=300, seed=55):
    rng = np.random.default_rng(seed)
    one = np.ones(n)
    return build(n, rng, one, B.S0 * one, B.F0 * one, scene == "drag", extra=2.5)


def derive(d, kind, a=1.0, b=1, keep_meta=False):
    """Crop/transform the long base episodes into a test-mode dataset whose context ends at physical frame E0."""
    out = {}
    if b == 1:
        fr = np.arange(E0 - K + 1, d["cen"].shape[1])
    else:
        fr = np.arange(0, d["cen"].shape[1], b)
    c0 = B.CANVAS / 2
    out["cen"] = (c0 + a * (d["cen"][:, fr] - c0)).astype(np.float32)
    out["xy"] = (c0 + a * (d["xy"][:, fr] - c0)).astype(np.float32)
    out["box"] = (c0 + a * (d["box"] - c0)).astype(np.float32)
    act = d["actpx"].copy()
    if b > 1:   # impulses sit on even frames only, so they map exactly onto the strided frames
        act = act[:, fr] * b * a
    else:
        act = act[:, fr] * a
    out["actpx"] = act.astype(np.float32)
    rad_tr = d["rad"] * a
    out["r_px"] = d["r_px"] * a
    out["T"] = d["T"] / b
    tau = B.TAU_H
    out["n_fut"] = np.ceil(tau * out["T"]).astype(int)
    out["n_tot"] = K + out["n_fut"]
    radf = np.repeat(rad_tr[:, None], K, 1)
    out["rad"], out["T_hat"], out["gauge_ok"] = gauge_with_fallback(out["cen"], out["actpx"], radf,
                                                                    T_fallback=B.F0 * np.sqrt(B.R0 / B.G))
    out["rad"] = out["rad"].astype(np.float32); out["T_hat"] = out["T_hat"].astype(np.float32)
    out["lam"] = d["lam"]; out["pic"] = d["pic"]
    out["s"] = d["s"] * (1 if keep_meta else a)
    out["f"] = d["f"] / (1 if keep_meta else b)
    return out


def rollout(net, model, d):
    idx = np.arange(len(d["n_fut"]))
    with torch.no_grad():
        bt = batch(d, idx, model)
        pr = predict_px(net, model, d, idx, bt).numpy()
    return pr, bt["xy"].numpy(), bt["mask"].numpy()


def rms(x, mask):
    return np.sqrt((x * mask).sum(1) / mask.sum(1))


def load_net(model, path):
    base = model.startswith("raw") or model.startswith("len")
    net = M.PixelAR() if model.startswith("pix") else M.SubstepWM(known_g=not base, ctx=32 if base else 0,
                                                                  cond=2 if model.startswith(("rawg", "rawc")) else 0)
    net.load_state_dict(torch.load(path)); net.eval()
    return net


def main(scene="grav"):
    d = base_set(scene)
    D0 = derive(d, "base")
    TR = {"Z0.5": (0.5, 1), "Z2": (2.0, 1), "S2": (1.0, 2), "Fr": (0.25, 2)}
    out = {}
    for path in sorted(glob.glob(os.path.join(RES, "weights", f"{scene}_*.pt"))):
        name = os.path.basename(path)[:-3]
        model = name.split("_s")[0][len(scene) + 1:]
        net = load_net(model, path)
        p0, y0, m0 = rollout(net, model, D0)
        r0 = D0["r_px"][:, None]
        res = {"ID_err": float(np.mean(rms(((p0 - y0) ** 2).sum(-1) / r0 ** 2, m0)))}
        for tn, (a, b) in TR.items():
            for meta in (["cam", "sim"] if model == "metric" else ["cam"]):
                Dt = derive(d, tn, a, b, keep_meta=(meta == "sim"))
                pt, yt, mt = rollout(net, model, Dt)
                c0 = B.CANVAS / 2
                pinv = c0 + (pt - c0) / a                          # map back to the base camera
                J = mt.shape[1]
                ref = p0[:, b - 1::b][:, :J]; yref = y0[:, b - 1::b][:, :J]
                mm = mt[:, :ref.shape[1]] * m0[:, b - 1::b][:, :J]
                ref = ref[:, :mm.shape[1]]; yref = yref[:, :mm.shape[1]]
                pinv = pinv[:, :mm.shape[1]]; ytr = yt[:, :mm.shape[1]]; ptr = pt[:, :mm.shape[1]]
                sod = rms(((pinv - ref) ** 2).sum(-1) / r0 ** 2, mm)
                e_t = rms(((ptr - ytr) ** 2).sum(-1) / (r0 * a) ** 2, mm)
                e_0 = rms(((ref - yref) ** 2).sum(-1) / r0 ** 2, mm)
                viol = np.mean((sod > e_t + e_0 + 1e-3) | (np.abs(e_t - e_0) > sod + 1e-3))
                res[f"{tn}_{meta}"] = dict(SOD=float(np.mean(sod)), err_T=float(np.mean(e_t)), err_0=float(np.mean(e_0)),
                                           sandwich_violations=float(viol))
        out[name] = res
        print(name, {k: (round(v, 3) if isinstance(v, float) else {kk: round(vv, 3) for kk, vv in v.items()}) for k, v in res.items()})
    # Spearman over the zoo: mean SOD (cam, over transforms) vs mean error at the transformed conditions
    names = list(out)
    sod = [np.mean([out[n][f"{t}_cam"]["SOD"] for t in TR]) for n in names]
    err = [np.mean([out[n][f"{t}_cam"]["err_T"] for t in TR]) for n in names]
    gap = [np.mean([out[n][f"{t}_cam"]["err_T"] - out[n][f"{t}_cam"]["err_0"] for t in TR]) for n in names]
    rho_err = spearmanr(sod, err)[0]; rho_gap = spearmanr(sod, gap)[0]
    print(f"zoo of {len(names)} models: Spearman(SOD, err at transformed) = {rho_err:.3f}; Spearman(SOD, extrapolation gap) = {rho_gap:.3f}")
    out["_summary"] = dict(n_models=len(names), spearman_sod_err=float(rho_err), spearman_sod_gap=float(rho_gap))
    # falsification check: SOD_sim of the true physics under the Froude transform (zero iff similarity holds)
    lam = 0.25
    T = d["T"]; hf = 1 / T
    pos_in = None
    json.dump(out, open(os.path.join(RES, f"{scene}_sod.json"), "w"), indent=1)


def truth_sod(n=300, seed=77):
    """SOD of the exact simulator under the Froude transform lam = 1/4, gravity vs drag scene (dimensionless units:
    the transformed scene has the same dimensionless IC; under drag Pi_c changes by sqrt(lam))."""
    rng = np.random.default_rng(seed)
    one = np.ones(n)
    res = {}
    for drag in (False, True):
        ep = B.sample_episodes(n, rng, one, B.S0 * one, B.F0 * one, drag=drag)
        NF = int(np.ceil(B.TAU_H * ep["T"].max())) + 1
        p0 = ep["pos"][:, 0]
        v0 = (ep["pos"][:, 1] - ep["pos"][:, 0]) * 0  # same dimensionless initial velocity for both: use zero + kick
        v0 = np.stack([rng.uniform(-2, 2, n), rng.uniform(-1, 2, n)], -1)
        act = np.zeros((n, NF, 2))
        a = B.simulate(p0, v0.copy(), ep["W"], ep["Hb"], ep["hf"], act, NF, ep["pic"])
        b = B.simulate(p0, v0.copy(), ep["W"], ep["Hb"], ep["hf"], act, NF, ep["pic"] * np.sqrt(0.25))
        res["drag" if drag else "grav"] = float(np.mean(np.sqrt(((a - b) ** 2).sum(-1).mean(1))))
    print("SOD_sim of the exact simulator (radii), Froude lam=1/4:", res)
    return res


if __name__ == "__main__":
    sc = sys.argv[1] if len(sys.argv) > 1 else "grav"
    if sc == "truth":
        r = truth_sod(); json.dump(r, open(os.path.join(RES, "truth_sod.json"), "w"))
    else:
        main(sc)
