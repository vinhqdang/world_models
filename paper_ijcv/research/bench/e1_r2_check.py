"""State-level sim-ISR (R2 approximation) for the retuned E1 geometry: is r resolvable on collision contexts and
unresolved on no-contact contexts, at 32 and 48 px?  Measures centroid noise from actual renders, then builds the
relative-score set on a (log r, mu) grid and reports the readout width of the set by context type.
Run: python3 -I e1_r2_check.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from e1_sim import simulate
from e1_render import render, blob_centroids

GEOM = dict(gap=(0.06, 0.40), v=(0.5, 1.8), dt=1 / 15, T=12, vq=1.6, qgap=0.05, Hq=8, R=0.1)
rng = np.random.default_rng(1)
E = 0.9

def sim(v, gap, r, mu, T):
    return simulate(v, gap, r, mu, np.full(np.size(r), E), dt=GEOM["dt"], n_frames=T, R=GEOM["R"])

for H in (32, 48):
    ppm = H / 2.0
    # 1) centroid noise on single isolated pucks
    xs = rng.uniform(0.3, 1.7, (400, 1, 1))
    fr = render(xs, H=H, R=GEOM["R"], rng=rng)
    err = np.array([blob_centroids(fr[i, 0])[0] - xs[i, 0, 0] * ppm for i in range(400)])
    sc = err.std()
    print(f"H={H}: centroid error mean {err.mean():+.3f} px, sd {sc:.3f} px (puck radius {GEOM['R']*ppm:.1f} px)")
    # 2) grid
    lr = np.linspace(np.log(0.25), np.log(4), 96); mu = np.linspace(0.05, 0.8, 96)
    LR, MU = np.meshgrid(lr, mu, indexing="ij"); Rg, Mg = np.exp(LR.ravel()), MU.ravel()
    qpos, _ = sim(np.full(Rg.size, GEOM["vq"]), np.full(Rg.size, GEOM["qgap"]), Rg, Mg, GEOM["Hq"] + 1)
    yq = qpos[:, -1, 1] * ppm
    res = {"i": [], "nc": []}
    sig = max(sc, 0.05)
    for trial in range(300):
        r0 = np.exp(rng.uniform(np.log(0.25), np.log(4))); m0 = rng.uniform(0.05, 0.8)
        v = rng.uniform(*GEOM["v"]); gap = rng.uniform(*GEOM["gap"])
        pos, coll = sim(np.array([v]), np.array([gap]), np.array([r0]), np.array([m0]), GEOM["T"])
        typ = "i" if (coll[0] > 0 and coll[0] <= GEOM["T"] - 3) else ("nc" if coll[0] < 0 else None)
        if typ is None:
            continue
        fr = render(pos, H=H, R=GEOM["R"], rng=rng)[0]
        # observed centroids; frames where blobs merge are dropped (count != 2)
        obs = [blob_centroids(fr[t]) for t in range(GEOM["T"])]
        gp, _ = sim(np.full(Rg.size, v), np.full(Rg.size, gap), Rg, Mg, GEOM["T"])
        gp = gp * ppm
        sse = np.zeros(Rg.size)
        for t in range(GEOM["T"]):
            if len(obs[t]) == 2:
                sse += ((gp[:, t, :] - np.array(obs[t])[None]) ** 2).sum(1)
            elif len(obs[t]) == 1:   # merged blob: centroid of two identical discs = mean position
                sse += 2 * (gp[:, t, :].mean(1) - obs[t][0]) ** 2
        sse /= sig ** 2
        s = sse - sse.min()
        inset = s <= 5.99
        res[typ].append(yq[inset].max() - yq[inset].min())
    rng_all = yq.max() - yq.min()
    for k, w in res.items():
        w = np.array(w)
        print(f"  type {k}: n={w.size} R2 readout width median {np.median(w):.2f} px, 90th pct {np.percentile(w,90):.2f} px, "
              f"fraction of readout range median {np.median(w)/rng_all:.2f} (range {rng_all:.1f} px)")
