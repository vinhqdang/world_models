"""Monte-Carlo of the E1 context and query geometry (DESIGN.md Sec. 6, E1; review BL-3d).

Reports, for candidate geometries: context-type fractions under the training prior and the test priors, and the
query readout (B's x-position in pixels at the readout frame) as a function of the mass ratio, i.e. whether the readout
resolves r at 32 and 48 px. Run: python3 -I e1_geometry_mc.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from e1_sim import simulate

rng = np.random.default_rng(0)
R_LO, R_HI, MU_LO, MU_HI = 0.25, 4.0, 0.05, 0.8
E_KNOWN = 0.9


def prior(name, n):
    if name == "train":
        mode = rng.random(n) < 0.9
        lr = np.where(mode, rng.normal(0, 0.1, n), rng.uniform(np.log(R_LO), np.log(R_HI), n))
        mu = np.where(mode, rng.normal(0.3, 0.03, n), rng.uniform(MU_LO, MU_HI, n))
    elif name == "P1":
        lo = rng.random(n) < 0.5
        lr = np.where(lo, rng.uniform(np.log(0.25), np.log(0.35), n), rng.uniform(np.log(2.5), np.log(4.0), n))
        mu = rng.uniform(MU_LO, MU_HI, n)
    elif name == "P2":
        lr = rng.uniform(np.log(R_LO), np.log(R_HI), n)
        mu = rng.uniform(0.05, 0.15, n)
    elif name == "P3":
        lr = rng.uniform(np.log(R_LO), np.log(R_HI), n)
        mu = rng.uniform(MU_LO, MU_HI, n)
    lr = np.clip(lr, np.log(R_LO), np.log(R_HI))
    mu = np.clip(mu, MU_LO, MU_HI)
    return np.exp(lr), mu


def context_types(geom, r, mu):
    n = r.size
    gap = rng.uniform(*geom["gap"], n)
    v = rng.uniform(*geom["v"], n)
    pos, coll = simulate(v, gap, r, mu, np.full(n, E_KNOWN), dt=geom["dt"], n_frames=geom["T"], R=geom.get("R", 0.06))
    T = geom["T"]
    # (i) collision with >= 3 frames after it (r identified); (iv) late collision (< 3 frames after); else no contact
    t1 = (coll > 0) & (coll <= T - 3)
    t4 = (coll > 0) & (coll > T - 3)
    va_end = (pos[:, -1, 0] - pos[:, -2, 0])
    moving = np.abs(va_end) > 1e-6
    t2 = (coll < 0) & ~moving
    t3 = (coll < 0) & moving
    # frames in which A moves (for mu identification) among no-contact contexts
    nmov = (np.abs(np.diff(pos[:, :, 0], axis=1)) > 1e-6).sum(1)
    inframe = ((pos >= 0.1 - 1e-9) & (pos <= 1.9 + 1e-9)).all(-1).mean()
    return dict(i=t1.mean(), ii=t2.mean(), iii=t3.mean(), iv_late=t4.mean(),
                min_moving_frames_nocontact=int(nmov[coll < 0].min()) if (coll < 0).any() else -1,
                frac_nocontact_A_moves_lt3_frames=float((nmov[coll < 0] < 3).mean()) if (coll < 0).any() else -1, frac_frames_inside=float(inframe))


def query_readout(geom, r, mu, px_per_m):
    n = r.size
    vq = np.full(n, geom["vq"])
    pos, coll = simulate(vq, np.full(n, geom["qgap"]), r, mu, np.full(n, E_KNOWN), dt=geom["dt"], n_frames=geom["Hq"] + 1, R=geom.get("R", 0.06))
    assert (coll > 0).all(), "query must always collide"
    return pos[:, -1, 1] * px_per_m


GEOMS = {
    "draft (Sec.6 v1)": dict(gap=(0.2, 0.8), v=(0.5, 1.5), dt=1 / 30, T=12, vq=1.6, qgap=0.05, Hq=11),
    "G4 (frozen)": dict(gap=(0.06, 0.40), v=(0.5, 1.8), dt=1 / 15, T=12, vq=1.6, qgap=0.05, Hq=8, R=0.1),
    "G5": dict(gap=(0.06, 0.45), v=(0.5, 1.8), dt=1 / 15, T=12, vq=1.6, qgap=0.05, Hq=8, R=0.1),
}

if __name__ == "__main__":
    N = 100_000
    for name, g in GEOMS.items():
        print(f"== {name}: {g}")
        for p in ["train", "P1", "P2", "P3"]:
            r, mu = prior(p, N)
            print(f"  {p:5s}", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in context_types(g, r, mu).items()})
        # readout resolution: B position at query frame vs r, for mu in {0.1,0.3,0.6}, at 32 and 48 px (track 2 m)
        rs = np.array([0.25, 0.35, 0.5, 1.0, 2.0, 2.5, 3.0, 4.0])
        for H in (32, 48):
            ppm = H / 2.0
            rows = []
            for m in (0.1, 0.3, 0.6):
                y = query_readout(g, rs, np.full(rs.size, m), ppm)
                rows.append(f"mu={m}: " + " ".join(f"{v:5.1f}" for v in y))
            print(f"  H={H} B x[px] at r={list(rs)}\n    " + "\n    ".join(rows))
        # type-(ii) identified readout width (range over r at fixed mu) vs resolution, over uniform mu
        mus = np.linspace(MU_LO, MU_HI, 16)
        rr = np.exp(np.linspace(np.log(R_LO), np.log(R_HI), 64))
        W = []
        for m in mus:
            y = query_readout(g, rr, np.full(rr.size, m), 32 / 2.0)
            W.append(y.max() - y.min())
        print(f"  H=32 R3 width on no-contact contexts (px), over mu grid: min {min(W):.1f} median {np.median(W):.1f} max {max(W):.1f}; readout range over Theta (px): ", end="")
        Mg, Rg = np.meshgrid(mus, rr)
        y = query_readout(g, Rg.ravel(), Mg.ravel(), 16.0)
        print(f"{y.max()-y.min():.1f}")
