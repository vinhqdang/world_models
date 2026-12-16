"""Build E2-G2 (MuJoCo) track datasets in the format of data_g2.py. Dynamics from MuJoCo; tracks are the camera
projection of the simulated state plus Gaussian tracker noise whose sd is measured on rendered frames (mj_bench.py).
Usage: python mj_data.py [froude|unscaled] NOISE_PX"""
import os, sys, time
import numpy as np
import mj_scene as S
import box2d as B
from data_g2 import OUT, TRAIN_BOX, gauge_with_fallback

F0 = 35.0
EXT_R = 96 / 3.5        # orthographic extent in ball radii at the mid zoom -> r_px = 3.5 at 96 px
CONDS = {"ID": (1, 1, 1), "Z-": (1, .5, 1), "Z+": (1, 2, 1), "F-": (1, 1, .5), "F+": (1, 1, 2), "L-": (.5, 1, 1), "L+": (2, 1, 1)}


def build(n, rng, lam, sfac, f, froude, noise, extra, spin=True, stationary=False):
    K = B.K_CTX
    out = {k: [] for k in ("xy", "cen", "box", "actpx", "r_px", "T", "n_fut", "n_tot", "lam", "s", "f", "radtrk")}
    NFmax = 0
    rows = []
    for i in range(n):
        W, Hb = rng.uniform(8, 11, 2)
        r_m = S.R0 * lam[i]
        r_px = sfac[i] * lam[i] * S.IMG / EXT_R   # fixed camera (extent EXT_R*R0/sfac m): lam and zoom both scale r_px
        T = f[i] * np.sqrt(r_m / S.G)
        n_fut = int(np.ceil(8 * T)); n_tot = int(np.ceil((K + n_fut) * extra))
        p0 = [rng.uniform(1.5, W - 1.5), rng.uniform(2.5, Hb - 1.5)]
        a = rng.uniform(0, 2 * np.pi); sp = rng.uniform(0.5, 2.5)
        act = np.zeros((n_tot, 2))
        if stationary:   # ball at rest on the floor, launched a fixed Froude time (U[2.8, 3.0]) before the context end
            p0 = [rng.uniform(1.5, 5.0), 1.0]; sp = 0.0
            tl = rng.uniform(2.8, 3.0)
            kl = max(0, int(np.floor((K - 1 - tl * T) / 2)) * 2)
            b = rng.uniform(np.pi / 6, 5 * np.pi / 6); act[kl] += rng.uniform(1.5, 3.0) * np.array([np.cos(b), np.sin(b)])
        # E2 context impulse is a launch at frame 2 (upper half-plane, magnitude U[1.5, 2.5]) so that the context contains
        # free flight for the gauge; the two future impulses are as in E1
        if not stationary:
            b = rng.uniform(0.15 * np.pi, 0.85 * np.pi); act[2] += rng.uniform(1.5, 2.5) * np.array([np.cos(b), np.sin(b)])
        for k in list(rng.integers(K, n_tot - 1, size=2)):
            k = int(k) - int(k) % 2
            b = rng.uniform(0, 2 * np.pi); act[k] += rng.uniform(0.5, 2.0) * np.array([np.cos(b), np.sin(b)])
        ep = S.Episode(lam[i], W, Hb, froude, spin)
        traj = ep.run(p0, [sp * np.cos(a), sp * np.sin(a)], f[i], n_tot, act)
        tx = S.IMG / 2 + (traj[:, 0] - W / 2) * r_px
        ty = S.IMG / 2 - (traj[:, 1] - Hb / 2) * r_px
        xy = np.stack([tx, ty], -1)
        box = [S.IMG / 2 - W / 2 * r_px, S.IMG / 2 - Hb / 2 * r_px, S.IMG / 2 + W / 2 * r_px, S.IMG / 2 + Hb / 2 * r_px]
        hf = 1 / T
        apx = act * r_px * hf; apx[:, 1] *= -1
        sd = max(0.02, noise / r_px)   # measured on 96-px renders (mj_bench.py): about 0.1/r_px px per axis
        rows.append(dict(xy=xy, cen=xy + rng.normal(0, sd, xy.shape), box=box, actpx=apx, r_px=r_px, T=T,
                         n_fut=n_fut, n_tot=n_tot, lam=lam[i], s=sfac[i], f=f[i]))
        NFmax = max(NFmax, n_tot)
    pad = lambda x: np.concatenate([x, np.repeat(x[-1:], NFmax - len(x), 0)])
    d = dict(xy=np.stack([pad(r["xy"]) for r in rows]).astype(np.float32),
             cen=np.stack([pad(r["cen"]) for r in rows]).astype(np.float32),
             actpx=np.stack([np.concatenate([r["actpx"], np.zeros((NFmax - len(r["actpx"]), 2))]) for r in rows]).astype(np.float32),
             box=np.array([r["box"] for r in rows], np.float32))
    for k in ("r_px", "T", "n_fut", "n_tot", "lam", "s", "f"):
        d[k] = np.array([r[k] for r in rows])
    rad = d["r_px"][:, None] * (1 + rng.normal(0, 0.01, (n, NFmax)))
    d["rad"], d["T_hat"], d["gauge_ok"] = gauge_with_fallback(d["cen"], d["actpx"], rad, T_fallback=2.5)
    d["rad"] = d["rad"].astype(np.float32); d["T_hat"] = d["T_hat"].astype(np.float32)
    d["pic"] = np.zeros(n)
    # metric model: s is px per metre, f fps
    d["s"] = d["r_px"] / (S.R0 * d["lam"])
    return d


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "froude"
    noise = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
    spin = mode not in ("slide", "stat", "statu")
    stat = mode in ("stat", "statu")
    tag = {"froude": "mj", "unscaled": "mju", "slide": "mjs", "stat": "mjf", "statu": "mjfu"}[mode]
    rng = np.random.default_rng(7 if mode == "froude" else 8)
    t0 = time.time()
    lo, hi = np.log(TRAIN_BOX[0]), np.log(TRAIN_BOX[1])
    n_tr, n_te = 3000, 300
    u = lambda n: np.exp(rng.uniform(lo, hi, n))
    tr = build(n_tr, rng, u(n_tr), u(n_tr), F0 * u(n_tr), mode not in ("unscaled", "statu"), noise, 2.0, spin, stat)
    np.savez(os.path.join(OUT, f"{tag}_train.npz"), **tr)
    print("train built", time.time() - t0)
    for name, (l, sf, ff) in CONDS.items():
        te = build(n_te, rng, np.full(n_te, l), np.full(n_te, sf), np.full(n_te, F0 * ff), mode not in ("unscaled", "statu"), noise, 1.0, spin, stat)
        np.savez(os.path.join(OUT, f"{tag}_{name}.npz"), **te)
        print(name, "r_px", te["r_px"][0].round(2), "T*", te["T"][0].round(2), "gauge ok", te["gauge_ok"].mean().round(3),
              "median |T_hat/T-1|", np.median(np.abs(te["T_hat"] / te["T"] - 1)).round(4))
    print(f"{tag}: built in {time.time()-t0:.1f} s")
