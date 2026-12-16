"""Sanity-separation benchmark (DESIGN_G2.md 10): train one model on the train range and evaluate it at the test
conditions. Usage: python run_sep.py MODEL STEPS SEED [grav|drag] [threads]
MODEL in {pi_est, pi_orc, metric, pix, pix_aug, pi_noG}. Writes results/<scene>_<model>_s<seed>.json."""
import os, sys, json, time, math
import numpy as np
import torch
import box2d as B
import models_g2 as M
from data_g2 import CONDS, OUT

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
K = B.K_CTX


def load(tag, name):
    d = np.load(os.path.join(OUT, f"{tag}_{name}.npz"))
    return {k: d[k] for k in d.files}


def gauge_LT(model, d, idx):
    """Length unit L (px) and time unit T (frames) per episode for the substep models. d is the batch metadata
    (already transformed by any augmentation); idx is ignored when d is batch metadata."""
    idx = slice(None) if "_meta" in d else idx
    if model in ("pi_est", "pi_noG"):
        return d["rad"][idx], d["T_hat"][idx]
    if model == "pi_orc":
        return d["r_px"][idx], d["T"][idx]
    if model.startswith("raw"):     # no gauge: fixed px and frame units (train-range mid values)
        n = len(d["rad"][idx]); return np.full(n, 3.7, np.float32), np.full(n, 2.5, np.float32)
    if model.startswith("len"):     # length gauge only (tracked radius), fixed frame unit
        return d["rad"][idx], np.full(len(d["rad"][idx]), 2.5, np.float32)
    if model == "metric":   # known camera: px per R0 metres and frames per sqrt(R0/g) seconds
        return d["s"][idx] * B.R0, d["f"][idx] * math.sqrt(B.R0 / B.G)
    raise ValueError(model)


def batch(d, idx, model, rng=None, aug=False, hcur=None):
    """Test mode (rng None): context = first K frames, horizon = n_fut. Training mode: random window of K context frames
    followed by min(hcur, available) frames; B2 augmentation (zoom, stride) applied before windowing."""
    n_fut = d["n_fut"][idx].copy()
    cen, box, act, rad = d["cen"][idx], d["box"][idx], d["actpx"][idx], d["rad"][idx].copy()
    xy = d["xy"][idx]
    n_av = d["n_tot"][idx].copy()
    meta = {k: d[k][idx].astype(np.float64).copy() for k in ("rad", "T_hat", "r_px", "T", "s", "f")}
    meta["_meta"] = True
    if aug:  # B2: zoom a in [0.5, 2] (log-uniform) about the canvas centre, stride b in {1, 2}
        a = np.exp(rng.uniform(np.log(0.5), np.log(2.0), len(idx))).astype(np.float32)
        c0 = B.CANVAS / 2
        cen = c0 + a[:, None, None] * (cen - c0); xy = c0 + a[:, None, None] * (xy - c0)
        box = c0 + a[:, None] * (box - c0); act = act * a[:, None, None]; rad = rad * a
        meta["rad"] *= a; meta["r_px"] *= a; meta["s"] *= a
        st = rng.random(len(idx)) < 0.5
        if st.any():
            cen2, xy2, act2 = cen.copy(), xy.copy(), act.copy()
            F2 = (cen.shape[1] + 1) // 2
            cen2[:, :F2] = cen[:, ::2]; xy2[:, :F2] = xy[:, ::2]
            act2[:, :F2] = act[:, ::2] * 2
            cen = np.where(st[:, None, None], cen2, cen); xy = np.where(st[:, None, None], xy2, xy)
            act = np.where(st[:, None, None], act2, act)
            n_av = np.where(st, (n_av + 1) // 2, n_av)
            for k in ("T_hat", "T", "f"):
                meta[k] = np.where(st, meta[k] / 2, meta[k])
    if rng is not None:
        n_fut = np.minimum(hcur if hcur else 10 ** 6, n_av - K)
        start = (rng.random(len(idx)) * (n_av - K - n_fut + 1)).astype(int)
    else:
        start = np.zeros(len(idx), int)
    nmax = int(n_fut.max())
    F = cen.shape[1]
    ii = np.clip(start[:, None] + np.arange(K + nmax)[None], 0, F - 1)
    rows = np.arange(len(idx))[:, None]
    cen, act, xy = cen[rows, ii], act[rows, ii], xy[rows, ii]
    t = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)
    return dict(meta=meta, cen=t(cen), box=t(box), act=t(act), rad=t(rad), xy=t(xy[:, K:K + nmax]),
                n_fut=torch.as_tensor(n_fut), mask=t(np.arange(nmax)[None] < n_fut[:, None]))


def predict_px(net, model, d, idx, bt):
    if model.startswith("pix"):
        return net(bt["cen"], bt["box"], bt["rad"], bt["act"], K, bt["n_fut"])
    md = bt["meta"]
    L, T = (torch.as_tensor(np.asarray(v, np.float64), dtype=torch.float32) for v in gauge_LT(model, md, idx))
    P, W, Hb, hf, a = M.gauge_frame(bt["cen"], bt["box"], bt["act"], L, T)
    p, v = M.init_state(P, hf, K)
    if model.startswith("raw") or model.startswith("len"):   # gravity unknown in these units: no free-flight correction
        v = v + 0.5 * torch.stack([torch.zeros_like(hf), hf], -1)
    radin = bt["rad"] / L
    if model == "pi_noG":   # no hard-coded gravity: the free-flight init correction is still exact in gauge units
        pass
    e = net.encode(P[:, :K], a[:, :K], hf) if net.ctx else None
    if model.startswith("rawg"):   # A2: estimated gauge given as an input (conditioning), not used to normalise
        cond = torch.stack([torch.log(torch.as_tensor(md["rad"]) / 3.7), torch.log(torch.as_tensor(md["T_hat"]) / 2.5)], -1)
        e = torch.cat([e, cond.float()], -1)
    if model.startswith("rawc"):   # B3: known calibration given as an input
        cond = torch.stack([torch.log(torch.as_tensor(md["s"]) / B.S0), torch.log(torch.as_tensor(md["f"]) / B.F0)], -1)
        e = torch.cat([e, cond.float()], -1)
    pr = net.rollout(p, v, W, Hb, radin, hf, a[:, K - 1:], bt["n_fut"], e)
    x = bt["box"][:, None, 0] + L[:, None] * pr[..., 0]
    y = bt["box"][:, None, 3] - L[:, None] * pr[..., 1]
    return torch.stack([x, y], -1)


def evaluate(net, model, d, bs=300):
    n = len(d["n_fut"])
    errs = []
    with torch.no_grad():
        for i in range(0, n, bs):
            idx = np.arange(i, min(n, i + bs))
            bt = batch(d, idx, model)
            pr = predict_px(net, model, d, idx, bt)
            e = ((pr - bt["xy"]) ** 2).sum(-1) / torch.as_tensor(d["r_px"][idx], dtype=torch.float32)[:, None] ** 2
            e = torch.sqrt((e * bt["mask"]).sum(1) / bt["mask"].sum(1))
            errs.append(torch.nan_to_num(e, nan=1e3).numpy())
    e = np.concatenate(errs)
    return dict(median=float(np.median(e)), mean=float(np.mean(np.minimum(e, 100))), p90=float(np.quantile(e, 0.9)))


def main():
    model, steps, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    tag = sys.argv[4] if len(sys.argv) > 4 else "grav"
    torch.set_num_threads(int(sys.argv[5]) if len(sys.argv) > 5 else 1)
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    tr = load(tag, "train")
    base = model.startswith("raw") or model.startswith("len")
    net = M.PixelAR() if model.startswith("pix") else M.SubstepWM(known_g=not (base or model == "pi_noG"), ctx=32 if base else 0,
                                                                  cond=2 if model.startswith(("rawg", "rawc")) else 0)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n = len(tr["n_fut"]); bs = 64
    t0 = time.time(); losses = []
    for it in range(steps):
        idx = rng.choice(n, bs, replace=False)
        hcur = 6 if it < steps // 4 else (12 if it < steps // 2 else None)
        bt = batch(tr, idx, model, rng, aug=model.endswith("_aug"), hcur=hcur)
        pr = predict_px(net, model, tr, idx, bt)
        tgt = bt["cen"][:, K:K + pr.shape[1]]
        l = ((((pr - tgt) ** 2).sum(-1) / bt["rad"][:, None] ** 2) * bt["mask"]).sum() / bt["mask"].sum()
        opt.zero_grad(); l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step(); losses.append(float(l.detach()))
    t_train = time.time() - t0
    res = dict(model=model, steps=steps, seed=seed, scene=tag, ms_per_step=1e3 * t_train / steps,
               final_loss=float(np.mean(losses[-100:])), threads=torch.get_num_threads())
    t1 = time.time()
    for name in CONDS:
        res[name] = evaluate(net, model, load(tag, name))
    res["eval_s"] = time.time() - t1
    os.makedirs(RES, exist_ok=True)
    os.makedirs(os.path.join(RES, "weights"), exist_ok=True)
    torch.save(net.state_dict(), os.path.join(RES, "weights", f"{tag}_{model}_s{seed}_n{steps}.pt"))
    with open(os.path.join(RES, f"{tag}_{model}_s{seed}_n{steps}.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: (v if not isinstance(v, dict) else round(v["median"], 3)) for k, v in res.items()}))


if __name__ == "__main__":
    main()
