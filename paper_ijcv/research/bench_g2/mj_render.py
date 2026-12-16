"""E2 v2 (review B-4): a truly rendered pipeline. MuJoCo simulates the stationary E2 episodes (mj_data.build, mode
'stat': no rotational joint, ball at rest, launch U[2.8, 3.0] Froude units before the context end, K = 16); every frame
is rendered with EGL (96 px RGB, 8x MSAA) and tracked from pixels (colour-weighted centroid and radius); the box is
measured from the wall/floor pixels of the first frame (coverage-based sub-pixel edges); the gauge is estimated from the
tracked context with the v1 and v2 estimators. Writes caches mjr_<cond>.npz (and mjr_train.npz with 'train') in the
mj_data format, plus results2/e2_render.json (tracker error, box error, gauge per condition).
Usage: MUJOCO_GL=egl G2_K=16 python mj_render.py [test|train|COND] [n] [seed]"""
import os, sys, json, time
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("G2_K", "16")
import numpy as np
import mujoco
import mj_scene as S
import box2d as B
from mj_data import CONDS, EXT_R, F0
from data_g2 import OUT, TRAIN_BOX, gauge_with_fallback
from gauge2 import gauge_v2_with_fallback

K = B.K_CTX
RES2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results2")
IMG = S.IMG


def weights(img):
    R, G, Bc = img[..., 0], img[..., 1], img[..., 2]
    ball = np.clip((R - np.maximum(G, Bc) - 0.15) / 0.5, 0, 1)
    green = np.clip((G - np.maximum(R, Bc)) / 0.45, 0, 1)
    grey = np.where((np.abs(R - G) < 0.06) & (np.abs(G - Bc) < 0.06), np.clip(G / 0.51, 0, 1), 0.0)
    return ball, green, grey


def edge_scan(w, start, step):
    """Sub-pixel edge along a scanline: first pixel (from start, moving by step) with coverage > 0.02; the edge is at the
    covered fraction of that pixel."""
    i = start
    while 0 <= i < len(w):
        if w[i] > 0.02:
            return i + min(w[i], 1.0) if step < 0 else i + 1 - min(w[i], 1.0)
        i += step
    return np.nan


def measure_box(img, c_guess):
    """Inner box edges (left, top, right, bottom) in px from the wall (green) and floor (grey) coverage; median over
    scanlines that avoid the ball (red) and ramp (blue)."""
    ball, green, grey = weights(img)
    blue = np.clip((img[..., 2] - np.maximum(img[..., 0], img[..., 1]) - 0.15) / 0.4, 0, 1)
    obst = (ball > 0.02) | (blue > 0.02)
    cx, cy = c_guess
    L, R_, T, Bt = [], [], [], []
    for y in range(int(cy) - 12, int(cy) + 13, 2):
        if not obst[y].any():
            L.append(edge_scan(green[y], int(cx), -1)); R_.append(edge_scan(green[y], int(cx), +1))
    for x in range(int(cx) - 10, int(cx) + 3, 2):
        col_o = obst[:, x]
        if not col_o.any():
            T.append(edge_scan(green[:, x], int(cy), -1)); Bt.append(edge_scan(grey[:, x], int(cy), +1))
    return np.array([np.nanmedian(L), np.nanmedian(T), np.nanmedian(R_), np.nanmedian(Bt)])


def render_episode(ep, traj, extent_m, renderer):
    m, d = ep.m, ep.d
    cam = m.camera("c")
    m.cam_fovy[cam.id] = extent_m
    ys, xs = np.mgrid[0:IMG, 0:IMG] + 0.5
    cen, rad = np.zeros_like(traj), np.zeros(len(traj))
    boxes = []
    for k, p in enumerate(traj):
        d.qpos[:2] = [p[0] * ep.r - ep.W * ep.r / 2, p[1] * ep.r - ep.Hb * ep.r / 2]
        mujoco.mj_forward(m, d)
        renderer.update_scene(d, "c")
        img = renderer.render().astype(np.float32) / 255.0
        w = weights(img)[0]
        cen[k] = [(w * xs).sum() / w.sum(), (w * ys).sum() / w.sum()]
        rad[k] = np.sqrt(w.sum() / np.pi)
        if k < K and k % 3 == 0:                   # several context frames: the ball cannot block all of them
            boxes.append(measure_box(img, (IMG / 2, IMG / 2)))
    box = np.nanmedian(np.array(boxes), 0)
    return cen, rad, box


def build_rendered(n, rng, lam, sfac, f, extra):
    out = []
    for i in range(n):
        W, Hb = rng.uniform(8, 11, 2)
        r_m = S.R0 * lam[i]
        r_px = sfac[i] * lam[i] * IMG / EXT_R
        T = f[i] * np.sqrt(r_m / S.G)
        n_fut = int(np.ceil(8 * T)); n_tot = int(np.ceil((K + n_fut) * extra))
        act = np.zeros((n_tot, 2))
        p0 = [rng.uniform(1.5, 5.0), 1.0]
        # v2 (review A-9, G6): tau_l ~ U[2.4, 2.8] (stochastic rounding); launch at the closest frame with the parity of the context end, so that
        # every impulse lies on the stride-2 grid that ends at frame K-1
        tl = rng.uniform(2.4, 2.8)
        x = (K - 2 - tl * T) / 2                              # launch frame 2x + 1; stochastic rounding: E[tau_l] = tl
        j = int(np.floor(x)) + int(rng.random() < x - np.floor(x))
        kl = max(1, 2 * j + 1)
        b = rng.uniform(np.pi / 6, 5 * np.pi / 6); act[kl] += rng.uniform(1.5, 3.0) * np.array([np.cos(b), np.sin(b)])
        for k in list(rng.integers(K, n_tot - 1, size=2)):
            k = int(k) - int(k) % 2 + 1                       # odd frames (parity of K-1 = 15)
            k = min(k, n_tot - 2)
            b = rng.uniform(0, 2 * np.pi); act[k] += rng.uniform(0.5, 2.0) * np.array([np.cos(b), np.sin(b)])
        ep = S.Episode(lam[i], W, Hb, True, spin=False)
        traj = ep.run(p0, [0.0, 0.0], f[i], n_tot, act)
        rr = mujoco.Renderer(ep.m, IMG, IMG)
        cen, rad, box = render_episode(ep, traj, EXT_R * S.R0 / sfac[i], rr)
        rr.close()
        tx = IMG / 2 + (traj[:, 0] - W / 2) * r_px
        ty = IMG / 2 - (traj[:, 1] - Hb / 2) * r_px
        box_true = [IMG / 2 - W / 2 * r_px, IMG / 2 - Hb / 2 * r_px, IMG / 2 + W / 2 * r_px, IMG / 2 + Hb / 2 * r_px]
        apx = act * r_px / T; apx[:, 1] *= -1
        out.append(dict(xy=np.stack([tx, ty], -1), cen=cen, radtrk=rad, box=box, box_true=box_true, actpx=apx,
                        r_px=r_px, T=T, n_fut=n_fut, n_tot=n_tot, lam=lam[i], s=sfac[i], f=f[i], kl=kl))
    NF = max(r["n_tot"] for r in out)
    pad = lambda x: np.concatenate([x, np.repeat(x[-1:], NF - len(x), 0)])
    d = {k: np.stack([pad(r[k]) for r in out]).astype(np.float32) for k in ("xy", "cen")}
    d["radtrk"] = np.stack([pad(r["radtrk"][:, None])[:, 0] for r in out]).astype(np.float32)
    d["actpx"] = np.stack([np.concatenate([r["actpx"], np.zeros((NF - len(r["actpx"]), 2))]) for r in out]).astype(np.float32)
    d["box"] = np.array([r["box"] for r in out], np.float32)
    d["box_true"] = np.array([r["box_true"] for r in out], np.float32)
    for k in ("r_px", "T", "n_fut", "n_tot", "lam", "s", "f", "kl"):
        d[k] = np.array([r[k] for r in out])
    sl = slice(0, K)
    d["rad"], d["T_hat"], d["gauge_ok"] = gauge_with_fallback(d["cen"][:, sl], d["actpx"][:, sl], d["radtrk"][:, sl], T_fallback=2.5)
    _, d["T_hat2"], d["gauge_ok2"] = gauge_v2_with_fallback(d["cen"][:, sl], d["actpx"][:, sl], d["radtrk"][:, sl], d["box"], 2.5)
    d["pic"] = np.zeros(n); d["c0"] = np.zeros(n, int)
    d["s"] = d["r_px"] / (S.R0 * d["lam"])
    return d


def summary(d):
    K_ = K
    e = np.sqrt(((d["cen"][:, :K_] - d["xy"][:, :K_]) ** 2).sum(-1))
    tau_l = (K_ - 1 - d["kl"]) / d["T"]
    res = dict(n=int(len(d["T"])), r_px=float(d["r_px"][0]), T=float(d["T"][0]), track_err_px=float(np.mean(e)),
               radius_bias=float(np.median(np.median(d["radtrk"][:, :K_], 1) / d["r_px"] - 1)),
               box_err_px=float(np.nanmedian(np.abs(d["box"] - d["box_true"]))),
               box_fail=float(np.mean(~np.isfinite(d["box"]).all(1))),
               tau_launch_mean=float(np.mean(tau_l)), tau_launch_sd=float(np.std(tau_l)))
    for tag, T_hat, ok in (("v1", d["T_hat"], d["gauge_ok"]), ("v2", d["T_hat2"], d["gauge_ok2"])):
        dT = np.abs(T_hat / d["T"] - 1)
        res[f"gauge_ok_{tag}"] = float(ok.mean())
        res[f"median_dT_{tag}"] = float(np.median(dT[ok])) if ok.any() else float("nan")
        res[f"p90_dT_{tag}"] = float(np.quantile(dT[ok], 0.9)) if ok.any() else float("nan")
    return res


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "test"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 31
    rng = np.random.default_rng(seed)
    t0 = time.time()
    os.makedirs(RES2, exist_ok=True)
    if what == "train":
        lo, hi = np.log(TRAIN_BOX)
        u = lambda: np.exp(rng.uniform(lo, hi, n))
        d = build_rendered(n, rng, u(), u(), F0 * u(), 2.0)
        np.savez(os.path.join(OUT, f"mjr_train_s{seed}.npz"), **d)
        nfr = int(d["n_tot"].sum())
        print("train", n, "episodes", nfr, "frames", f"{time.time()-t0:.0f} s", f"{1e3*(time.time()-t0)/nfr:.2f} ms/frame")
    else:
        conds = list(CONDS) if what == "test" else [what]
        for c in conds:
            l, sf, ff = CONDS[c]
            one = np.ones(n)
            t1 = time.time()
            d = build_rendered(n, rng, l * one, sf * one, F0 * ff * one, 1.0)
            np.savez(os.path.join(OUT, f"mjr_{c}.npz"), **d)
            res = summary(d)
            res["ms_per_frame"] = 1e3 * (time.time() - t1) / int(d["n_tot"].sum())
            fn = os.path.join(RES2, "e2_render.json")
            allr = json.load(open(fn)) if os.path.exists(fn) else {}
            allr[c] = res
            json.dump(allr, open(fn, "w"), indent=1)
            print(c, {k: round(v, 4) for k, v in res.items()}, flush=True)
