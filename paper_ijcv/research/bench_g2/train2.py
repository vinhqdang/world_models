"""G2 benchmark v2: train one method on one scene and save checkpoints (DESIGN_G2.md v2, Sections 5, 10).
Usage: python train2.py METHOD SEED [STEPS] [SCENE]      (one torch thread; run at most 4 processes)

METHOD ids (DESIGN_G2.md v2, Table 5.1):
  pi       pi-WM, estimated gauge (tracked radius, gravity-curvature T*), gravity hard-coded
  O        oracle gauge (true r_px, T*)
  A3       pi-gauge, learned gravity (review S-4; v1 code name pi_noG)
  B5       calibrated Froude: length unit = tracked radius, T* = f sqrt((r_hat / s) / g) from the calibration (review S-3)
  B4       metric units (fixed R0 and calibration)
  A0       raw px / frames, GRU context code, learned gravity
  A0aug    A0 + augmentation 'aug' (zoom logU[0.5, 2], stride 2 with p = 0.5)
  A0augp   A0 + augmentation 'augp' (zoom logU[0.25, 4]; time factor u in {1/2, 1, 3/2, 2} with p {.3, .3, .2, .2};
           u > 1 = cubic-spline temporal upsampling, inexact at contacts; impulses on even frames map to integer frames)
  A2, A2p  gauge (log r_hat, log T_hat) as an input + aug / augp
  B3, B3p  calibration (log s, log f) as an input + aug / augp
  A1       length gauge only (ablation)
  P1, P2   pixel-space autoregressive GRU model, plain / aug
  A0w, A2w, B3w   no augmentation, trained on the wide law (review S-2 reference)
Checkpoints at 1500, 3000, 6000 (and 12000, 24000 for long runs) are saved for the SOD zoo.
"""
import os, sys, json, time, math
import numpy as np
import torch
from scipy.interpolate import CubicSpline
import box2d as B
import models_g2 as M
from data_g2 import OUT

K = B.K_CTX
RES2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results2")

# method -> (gauge kind, augmentation, training cache)
METHODS = {
    "pi": ("pi_est", None, "train"), "O": ("pi_orc", None, "train"), "A3": ("pi_noG", None, "train"),
    "B5": ("calfr", None, "train"), "B4": ("metric", None, "train"),
    "A0": ("raw", None, "train"), "A0aug": ("raw", "aug", "train"), "A0augp": ("raw", "augp", "train"),
    "A2": ("rawg", "aug", "train"), "A2p": ("rawg", "augp", "train"),
    "B3": ("rawc", "aug", "train"), "B3p": ("rawc", "augp", "train"),
    "A1": ("len", None, "train"), "P1": ("pix", None, "train"), "P2": ("pix", "aug", "train"),
    "A0w": ("raw", None, "wtrain"), "A2w": ("rawg", None, "wtrain"), "B3w": ("rawc", None, "wtrain"),
    # second point of the lr grid (3e-4) for the hard-coded-gravity models (plateau check, DESIGN_G2.md v2 10.2)
    "piL": ("pi_est", None, "train"), "B4L": ("metric", None, "train"), "OL": ("pi_orc", None, "train"),
    "A2L": ("rawg", "aug", "train"),
    # contact-gated residual (DESIGN_G2.md v2 3.4): same nets, residual active only near walls
    "piG": ("pi_est", None, "train"), "A2G": ("rawg", "aug", "train"), "A3G": ("pi_noG", None, "train"),
    "OG": ("pi_orc", None, "train"), "B4G": ("metric", None, "train"), "A0augG": ("raw", "aug", "train"),
    "B3G": ("rawc", "aug", "train"), "B5G": ("calfr", None, "train"),
}
# evaluation only: the committed v1 seed-0 pi-WM weights (results/weights/grav_pi_est_s0_n6000.pt), the one measured run
# that escaped the training plateau; used to report pi-WM's best case (DESIGN_G2.md v2 10.2)
METHODS["piV1"] = ("pi_est", None, "train")
GATED = {"piG", "A2G", "A3G", "OG", "B4G", "A0augG", "B3G", "B5G"}
LR = {"piL": 3e-4, "B4L": 3e-4, "OL": 3e-4, "A2L": 3e-4}


def load(scene, name):
    if scene.startswith("mj"):                  # E2 caches (mj_render.py / mj_data.py), context starts at frame 0
        d = np.load(os.path.join(OUT, f"{scene}_{name}.npz"))
        return {k: d[k] for k in d.files}
    tag = "v2wide" if name == "wtrain" else f"v2{scene}"
    d = np.load(os.path.join(OUT, f"{tag}_{'train' if name == 'wtrain' else name}.npz"))
    return {k: d[k] for k in d.files}


def make_net(kind, gate=False):
    if kind == "pix":
        return M.PixelAR()
    base = kind in ("raw", "rawg", "rawc", "len")
    return M.SubstepWM(known_g=not (base or kind == "pi_noG"), ctx=32 if base else 0,
                       cond=2 if kind in ("rawg", "rawc") else 0, gate=gate)


def gauge_LT(kind, md):
    n = len(md["rad"])
    if kind in ("pi_est", "pi_noG"):
        return md["rad"], md["T_hat"]
    if kind == "pi_orc":
        return md["r_px"], md["T"]
    if kind == "calfr":     # calibrated Froude: r_m = r_hat / s, T* = f sqrt(r_m / g)
        return md["rad"], md["f"] * np.sqrt(md["rad"] / md["s"] / B.G)
    if kind in ("raw", "rawg", "rawc"):
        return np.full(n, 3.7), np.full(n, 2.5)
    if kind == "len":
        return md["rad"], np.full(n, 2.5)
    if kind == "metric":
        return md["s"] * B.R0, md["f"] * math.sqrt(B.R0 / B.G)
    raise ValueError(kind)


META = ("rad", "T_hat", "r_px", "T", "s", "f")


def time_resample(cen, xy, act, u, n_av):
    """Temporal resampling of one episode by factor u (u = 1/2: stride 2; u in {3/2, 2}: cubic-spline upsampling).
    Impulse after frame k (k even) -> after frame u k; magnitude (px/frame) / u."""
    F = cen.shape[0]
    if u == 0.5:
        F2 = (F + 1) // 2
        return cen[::2], xy[::2], act[::2] * 2, (n_av + 1) // 2
    Fu = int(math.floor((F - 1) * u)) + 1
    t = np.arange(Fu) / u
    cs = CubicSpline(np.arange(F), np.concatenate([cen, xy], 1), axis=0)
    z = cs(t)
    a2 = np.zeros((Fu, 2), np.float32)
    ks = np.nonzero(np.abs(act).sum(1) > 0)[0]
    for k in ks:
        j = int(round(k * u))
        if j < Fu:
            a2[j] += act[k] / u
    return z[:, :2].astype(np.float32), z[:, 2:].astype(np.float32), a2, int(math.floor((n_av - 1) * u)) + 1


def train_batch(d, idx, rng, aug, hcur):
    """Training window: augmentation (zoom about the canvas centre, time resampling) then a random window of K context
    frames and min(hcur, available) future frames."""
    meta = {k: d[k][idx].astype(np.float64).copy() for k in META}
    cen, xy, act, box = d["cen"][idx].copy(), d["xy"][idx].copy(), d["actpx"][idx].copy(), d["box"][idx].copy()
    n_av = d["n_tot"][idx].copy()
    rad = d["rad"][idx].astype(np.float64).copy()
    nb = len(idx)
    if aug:
        lo, hi = (0.5, 2.0) if aug == "aug" else (0.25, 4.0)
        a = np.exp(rng.uniform(np.log(lo), np.log(hi), nb))
        c0 = B.CANVAS / 2
        cen = c0 + a[:, None, None] * (cen - c0); xy = c0 + a[:, None, None] * (xy - c0)
        box = c0 + a[:, None] * (box - c0); act = act * a[:, None, None]; rad = rad * a
        for k in ("rad", "r_px", "s"):
            meta[k] = meta[k] * a
        if aug == "aug":
            us = np.where(rng.random(nb) < 0.5, 0.5, 1.0)
        else:
            us = rng.choice([0.5, 1.0, 1.5, 2.0], nb, p=[0.3, 0.3, 0.2, 0.2])
        rows = []
        for i in range(nb):
            if us[i] == 1.0:
                rows.append((cen[i], xy[i], act[i], n_av[i]))
            else:
                rows.append(time_resample(cen[i], xy[i], act[i], us[i], n_av[i]))
        Fm = max(r[0].shape[0] for r in rows)
        padf = lambda x: np.concatenate([x, np.repeat(x[-1:], Fm - len(x), 0)]) if len(x) < Fm else x
        cen = np.stack([padf(r[0]) for r in rows]); xy = np.stack([padf(r[1]) for r in rows])
        act = np.stack([np.concatenate([r[2], np.zeros((Fm - len(r[2]), 2), np.float32)]) for r in rows])
        n_av = np.array([r[3] for r in rows])
        for k in ("T_hat", "T", "f"):
            meta[k] = meta[k] * us
    n_fut = np.minimum(hcur if hcur else 10 ** 6, n_av - K)
    start = (rng.random(nb) * (n_av - K - n_fut + 1)).astype(int)
    return make_bt(cen, xy, act, box, rad, meta, start, n_fut, K)


def make_bt(cen, xy, act, box, rad, meta, start, n_fut, Kc):
    nmax = int(n_fut.max())
    F = cen.shape[1]
    ii = np.clip(start[:, None] + np.arange(Kc + nmax)[None], 0, F - 1)
    rows = np.arange(len(start))[:, None]
    t = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)
    return dict(meta=meta, cen=t(cen[rows, ii]), box=t(box), act=t(act[rows, ii]), rad=t(rad),
                xy=t(xy[rows, ii][:, Kc:Kc + nmax]), n_fut=torch.as_tensor(n_fut),
                mask=t(np.arange(nmax)[None] < n_fut[:, None]), K=Kc)


def predict_px(net, kind, bt):
    Kc = bt["K"]
    if kind == "pix":
        return net(bt["cen"], bt["box"], bt["rad"], bt["act"], Kc, bt["n_fut"])
    md = bt["meta"]
    L, T = (torch.as_tensor(np.asarray(v, np.float64), dtype=torch.float32) for v in gauge_LT(kind, md))
    P, W, Hb, hf, a = M.gauge_frame(bt["cen"], bt["box"], bt["act"], L, T)
    p, v = M.init_state(P, hf, Kc)
    if kind in ("raw", "rawg", "rawc", "len"):
        v = v + 0.5 * torch.stack([torch.zeros_like(hf), hf], -1)
    radin = bt["rad"] / L
    e = net.encode(P[:, :Kc], a[:, :Kc], hf) if net.ctx else None
    if kind == "rawg":
        cond = torch.as_tensor(np.stack([np.log(md["rad"] / 3.7), np.log(md["T_hat"] / 2.5)], -1), dtype=torch.float32)
        e = torch.cat([e, cond], -1)
    if kind == "rawc":
        cond = torch.as_tensor(np.stack([np.log(md["s"] / B.S0), np.log(md["f"] / B.F0)], -1), dtype=torch.float32)
        e = torch.cat([e, cond], -1)
    pr = net.rollout(p, v, W, Hb, radin, hf, a[:, Kc - 1:], bt["n_fut"], e)
    x = bt["box"][:, None, 0] + L[:, None] * pr[..., 0]
    y = bt["box"][:, None, 3] - L[:, None] * pr[..., 1]
    return torch.stack([x, y], -1)


def main():
    method, seed = sys.argv[1], int(sys.argv[2])
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
    scene = sys.argv[4] if len(sys.argv) > 4 else "grav"
    lr = LR.get(method, float(os.environ.get("G2_LR", "1e-3")))
    torch.set_num_threads(1)
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    kind, aug, trname = METHODS[method]
    tr = load(scene, trname)
    net = make_net(kind, method in GATED)
    opt = torch.optim.Adam(net.parameters(), lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n = len(tr["n_fut"]); bs = 64
    ck = {1500, 3000, 6000, 12000, 24000}
    os.makedirs(os.path.join(RES2, "weights"), exist_ok=True)
    t0 = time.time(); losses = []
    for it in range(steps):
        idx = rng.choice(n, bs, replace=False)
        hcur = 6 if it < steps // 4 else (12 if it < steps // 2 else None)
        bt = train_batch(tr, idx, rng, aug, hcur)
        pr = predict_px(net, kind, bt)
        tgt = bt["cen"][:, K:K + pr.shape[1]]
        l = ((((pr - tgt) ** 2).sum(-1) / bt["rad"][:, None] ** 2) * bt["mask"]).sum() / bt["mask"].sum()
        opt.zero_grad(); l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step(); losses.append(float(l.detach()))
        if it + 1 in ck:
            torch.save(net.state_dict(), os.path.join(RES2, "weights", f"{scene}_{method}_s{seed}_T{steps}_c{it+1}.pt"))
    res = dict(method=method, kind=kind, aug=aug, steps=steps, seed=seed, scene=scene, lr=lr,
               ms_per_step=1e3 * (time.time() - t0) / steps, final_loss=float(np.mean(losses[-100:])))
    with open(os.path.join(RES2, f"train_{scene}_{method}_s{seed}_T{steps}.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
