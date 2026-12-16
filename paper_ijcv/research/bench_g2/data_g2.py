"""Build tracked datasets for the G2 benchmark (train range and test conditions) and cache them as .npz."""
import os, sys, time
import numpy as np
import box2d as B

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
TRAIN_BOX = (0.8, 1.25)   # each of lam, s/S0, f/F0 log-uniform over this range
CONDS = {  # name: (lam, s-factor, f-factor); single-factor shifts by 2.5x from the mid camera
    "ID": (1, 1, 1), "Z-": (1, .4, 1), "Z+": (1, 2.5, 1), "F-": (1, 1, .4), "F+": (1, 1, 2.5),
    "L-": (.4, 1, 1), "L+": (2.5, 1, 1)}


def px_actions(ep):
    a = ep["act"] * (ep["r_px"] * ep["hf"])[:, None, None]
    return np.stack([a[..., 0], -a[..., 1]], -1)


def gauge_with_fallback(cen, actpx, rad, T_fallback):
    K = B.K_CTX
    r, g, T, ok = B.estimate_gauge(cen[:, :K], actpx[:, :K], rad[:, :K])
    bad = ~ok
    if bad.any():
        r2, g2, T2, ok2 = B.estimate_gauge(cen[bad, :K], actpx[bad, :K], rad[bad, :K], min_inliers=2)
        T[bad] = np.where(ok2, T2, T_fallback)
    return r, T, ok


def build(n, rng, lam, s, f, drag, extra):
    ep = B.sample_episodes(n, rng, lam, s, f, drag=drag, extra_frames_factor=extra)
    xy, box = B.to_px(ep)
    cen, rad = B.render_and_track(xy, ep["r_px"], rng)
    actpx = px_actions(ep)
    r_hat, T_hat, ok = gauge_with_fallback(cen, actpx, rad, T_fallback=B.F0 * np.sqrt(B.R0 / B.G))
    return dict(cen=cen.astype(np.float32), xy=xy.astype(np.float32), box=box.astype(np.float32),
                actpx=actpx.astype(np.float32), rad=r_hat.astype(np.float32), T_hat=T_hat.astype(np.float32),
                gauge_ok=ok, r_px=ep["r_px"], T=ep["T"], n_fut=ep["n_fut"], n_tot=ep["n_tot"],
                lam=ep["lam"], s=ep["s"], f=ep["f"], pic=ep["pic"])


def main(drag=False, n_tr=4000, n_te=300, seed=0):
    os.makedirs(OUT, exist_ok=True)
    tag = "drag" if drag else "grav"
    rng = np.random.default_rng(seed + (100 if drag else 0))
    t0 = time.time()
    lo, hi = np.log(TRAIN_BOX[0]), np.log(TRAIN_BOX[1])
    u = lambda: np.exp(rng.uniform(lo, hi, n_tr))
    tr = build(n_tr, rng, u(), B.S0 * u(), B.F0 * u(), drag, extra=2.0)
    np.savez(os.path.join(OUT, f"{tag}_train.npz"), **tr)
    nfr = int(tr["n_tot"].sum())
    for name, (l, sf, ff) in CONDS.items():
        te = build(n_te, rng, np.full(n_te, l), np.full(n_te, B.S0 * sf), np.full(n_te, B.F0 * ff), drag, extra=1.0)
        np.savez(os.path.join(OUT, f"{tag}_{name}.npz"), **te)
        nfr += int(te["n_tot"].sum())
        print(name, "gauge ok", te["gauge_ok"].mean().round(3), "median |T_hat/T-1|",
              np.median(np.abs(te["T_hat"] / te["T"] - 1)).round(4))
    print(f"{tag}: {nfr} frames rendered+tracked in {time.time()-t0:.1f} s")


if __name__ == "__main__":
    main(drag=len(sys.argv) > 1 and sys.argv[1] == "drag")
