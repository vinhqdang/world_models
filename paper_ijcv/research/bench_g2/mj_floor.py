"""E2 information floor: MuJoCo (true parameters) started from the tracked context (last-frame position, free-flight
velocity estimate with the true gauge). Usage: python mj_floor.py mjs"""
import os, sys, json
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import mj_scene as S
import box2d as B
from mj_data import CONDS
from data_g2 import OUT
K = B.K_CTX
tag = sys.argv[1] if len(sys.argv) > 1 else "mjs"
spin = tag not in ("mjs", "mjf", "mjfu")
out = {}
for name in CONDS:
    d = np.load(os.path.join(OUT, f"{tag}_{name}.npz"))
    n = len(d["r_px"]); errs = []
    for i in range(n):
        r = d["r_px"][i]; T = d["T"][i]; hf = 1 / T; box = d["box"][i]
        W = (box[2] - box[0]) / r; Hb = (box[3] - box[1]) / r
        P = np.stack([(d["cen"][i, :, 0] - box[0]) / r, (box[3] - d["cen"][i, :, 1]) / r], -1)
        p = P[K - 1]; v = (P[K - 1] - P[K - 2]) / hf - np.array([0, hf / 2])
        a = d["actpx"][i] / (r * hf); a[:, 1] *= -1
        nf = int(d["n_fut"][i])
        ep = S.Episode(d["lam"][i], W, Hb, tag not in ("mju", "mjfu"), spin)
        tr = ep.run(p, v, d["f"][i], nf + 1, a[K - 1:K + nf])[1:]
        xy = np.stack([box[0] + r * tr[:, 0], box[3] - r * tr[:, 1]], -1)
        e = np.sqrt((((xy - d["xy"][i, K:K + nf]) ** 2).sum(-1) / r ** 2).mean())
        errs.append(e)
    out[name] = float(np.median(errs))
    print(tag, name, round(out[name], 3), "mean", round(float(np.mean(errs)), 3))
json.dump(out, open(f"results/{tag}_floor.json", "w"))
