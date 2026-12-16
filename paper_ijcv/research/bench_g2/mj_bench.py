"""E2-G2 perception check: render MuJoCo episodes at 64 px, track the ball (colour weight), compare with the true
import os; os.environ.setdefault("MUJOCO_GL", "egl")
projection; gauge estimate from 12 rendered context frames; render time per frame."""
import time, numpy as np, mujoco
import mj_scene as S, box2d as B
from mj_data import CONDS, EXT_R, F0

rng = np.random.default_rng(3)
n = 40
for name, (l, sf, ff) in CONDS.items():
    errs, rerr, Terr, ok_all, tt, nf = [], [], [], [], 0.0, 0
    for i in range(n):
        W, Hb = rng.uniform(8, 11, 2)
        ep = S.Episode(l, W, Hb)
        r_m = S.R0 * l; T = F0 * ff * np.sqrt(r_m / S.G)
        p0 = [rng.uniform(1.5, W - 1.5), rng.uniform(3.5, Hb - 1.5)]
        a = rng.uniform(0, 2 * np.pi); sp = rng.uniform(0.5, 2.5)
        act = np.zeros((12, 2))
        traj = ep.run(p0, [sp * np.cos(a), sp * np.sin(a)], F0 * ff, 12, act)
        rr = mujoco.Renderer(ep.m, S.IMG, S.IMG)
        t0 = time.time()
        cen, rad, xy, r_px = S.render_track(ep, traj, EXT_R * S.R0 / sf, rr)   # camera fixed: lam changes r_px
        tt += time.time() - t0; nf += 12
        rr.close()
        errs.append(np.sqrt(((cen - xy) ** 2).sum(-1)).mean()); rerr.append(np.median(rad) / r_px - 1)
        r_h, g_h, T_h, ok = B.estimate_gauge(cen[None], np.zeros((1, 12, 2)), rad[None])
        ok_all.append(ok[0]); Terr.append(abs(T_h[0] / T - 1) if ok[0] else np.nan)
    errs = np.array(errs)
    print(f"{name}: r_px={r_px:.2f} T*={T:.2f} centroid err mean {errs.mean():.3f} px (median {np.median(errs):.3f}); "
          f"radius bias {np.mean(rerr):+.3f} sd {np.std(rerr):.3f}; gauge ok {np.mean(ok_all):.2f}, median |dT/T| {np.nanmedian(Terr):.4f}, "
          f"p90 {np.nanquantile(Terr, .9):.3f}; render+track {1e3*tt/nf:.1f} ms/frame")
