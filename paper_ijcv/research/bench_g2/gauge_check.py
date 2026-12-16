"""Gauge-estimator accuracy and render/track cost per test condition (DESIGN_G2.md 6.1, kill-test criterion P0)."""
import time, numpy as np
import box2d as B

CONDS = {  # name: (lam, s-factor, f-factor)
    "ID": (1, 1, 1), "Z-": (1, .4, 1), "Z+": (1, 2.5, 1), "F-": (1, 1, .4), "F+": (1, 1, 2.5),
    "L-": (.25, 1, 1), "L+": (2.5, 1, 1)}

def px_actions(ep):
    a = ep["act"] * (ep["r_px"] * ep["hf"])[:, None, None]
    return np.stack([a[..., 0], -a[..., 1]], -1)

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n = 400
    for name, (l, sf, ff) in CONDS.items():
        ep = B.sample_episodes(n, rng, np.full(n, l), np.full(n, B.S0 * sf), np.full(n, B.F0 * ff))
        xy, box = B.to_px(ep)
        K = B.K_CTX
        t0 = time.time()
        cen, rad = B.render_and_track(xy[:, :K], ep["r_px"], rng)
        dt = (time.time() - t0) / (n * K)
        trk = np.sqrt(((cen - xy[:, :K]) ** 2).sum(-1)).mean()
        r_hat, g_hat, T_hat, ok = B.estimate_gauge(cen, px_actions(ep)[:, :K], rad)
        g_true = ep["r_px"] / ep["T"] ** 2
        eg = np.abs(g_hat / g_true - 1)[ok]; er = np.abs(r_hat / ep["r_px"] - 1)
        eT = np.abs(T_hat / ep["T"] - 1)[ok]
        print(f"{name}: r_px={ep['r_px'][0]:.2f} T*={ep['T'][0]:.2f} g_px={g_true[0]:.3f} | track err {trk:.3f}px | "
              f"ok {ok.mean():.3f} | median |dg/g| {np.median(eg):.4f} p95 {np.quantile(eg,.95):.3f} | |dr/r| med {np.median(er):.4f} p95 {np.quantile(er,.95):.4f} | "
              f"|dT/T| med {np.median(eT):.4f} p95 {np.quantile(eT,.95):.3f} frac>0.2 {(np.abs(T_hat/ep['T']-1)>0.2)[ok].mean():.3f} | {dt*1e3:.3f} ms/frame")
