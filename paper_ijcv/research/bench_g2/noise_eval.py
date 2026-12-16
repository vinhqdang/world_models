"""Step 0c model part (review S-10): errors of trained models on the noise-sweep caches (tracker noise x1, x3, x10; gauge
re-estimated with the v2 estimator, caches v2gravG<k>_*). pi-WM is given its best case: the v1 seed-0 weights (the one
measured run that escaped the training plateau, DESIGN_G2.md v2 10.2), plus the v2 seed-0 weights; baselines use their
v2 seed-0 weights with the same noisy tracks and the same noisy gauge (TTS rules read T_hat). Floors: R-sim from the noisy
tracked context with the true gauge. Writes results2/noise_eval.json. Usage: python noise_eval.py"""
import os, json
import numpy as np
import torch
import box2d as B
import models_g2 as M
from ev2 import load_test, load_net, eval_variant, K
from train2 import METHODS, RES2

MODELS = [("pi(v1 s0)", "pi", "results/weights/grav_pi_est_s0_n6000.pt", ["std"]),
          ("pi(v2 s0)", "pi", "results2/weights/grav_pi_s0_T6000_c6000.pt", ["std"]),
          ("A2", "A2", "results2/weights/grav_A2_s0_T6000_c6000.pt", ["std", "tts", "ttsz"]),
          ("B3", "B3", "results2/weights/grav_B3_s0_T6000_c6000.pt", ["std", "ttsz"]),
          ("A0aug", "A0aug", "results2/weights/grav_A0aug_s0_T6000_c6000.pt", ["std", "ttsz"])]
CONDS = ["ID", "Z-", "Z+", "F+", "L-", "L+"]


def floor(d):
    n = len(d["T"]); Nmax = int(d["n_fut"].max()); c0 = int(d["c0"][0])
    t = lambda x: torch.as_tensor(np.asarray(x, np.float64))
    sl = slice(c0, c0 + K + Nmax)
    P, W, Hb, hf, a = M.gauge_frame(t(d["cen"][:, sl]), t(d["box"]), t(d["actpx"][:, sl]), t(d["r_px"]), t(d["T"]))
    p, v = M.init_state(P, hf, K)
    p, v, W, Hb, hf, a = (x.numpy() for x in (p, v, W, Hb, hf, a))
    pr = B.simulate(p, v, W, Hb, hf, a[:, K - 1:K + Nmax], Nmax + 1, np.zeros(n))[:, 1:]
    x = d["box"][:, None, 0] + d["r_px"][:, None] * pr[..., 0]; y = d["box"][:, None, 3] - d["r_px"][:, None] * pr[..., 1]
    yt = d["xy"][:, c0 + K:c0 + K + Nmax]
    m = np.arange(Nmax)[None] < d["n_fut"][:, None]
    e = (((np.stack([x, y], -1) - yt) ** 2).sum(-1)) / d["r_px"][:, None] ** 2
    return np.sqrt((e * m).sum(1) / m.sum(1))


def main():
    torch.set_num_threads(1)
    root = os.path.dirname(RES2)
    out = {}
    for k in (1, 3, 10):
        for c in CONDS:
            d = load_test(f"gravG{k}", c)
            fl = floor(d)
            row = {"floor": float(np.median(fl))}
            for lab, meth, path, variants in MODELS:
                net = load_net(meth, os.path.join(root, path))
                for v in variants:
                    e, _ = eval_variant(net, METHODS[meth][0], d, v)
                    row[f"{lab}|{v}"] = dict(E=float(np.median(e)), X=float(np.median(e - fl)))
            out[f"k{k}|{c}"] = row
            best = min((vv["X"], kk) for kk, vv in row.items() if kk != "floor" and not kk.startswith("pi"))
            print(k, c, "pi(v1) X", round(row["pi(v1 s0)|std"]["X"], 3), "pi(v2) X", round(row["pi(v2 s0)|std"]["X"], 3),
                  "best baseline", best[1], round(best[0], 3), flush=True)
    json.dump(out, open(os.path.join(RES2, "noise_eval.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
