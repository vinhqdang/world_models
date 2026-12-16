"""Reference predictors (no training) on the cached test conditions: B0 ballistic extrapolation in the estimated gauge
(parabola, ignores contacts: shows the scene is not solved by trajectory extrapolation) and R-sim (true simulator from
the gauge-estimated initial state: the floor of any gauge-based model). Usage: python ref_eval.py [grav|drag]"""
import sys, json, os
import numpy as np
import torch
import box2d as B
import models_g2 as M
from data_g2 import CONDS
from run_sep import load, batch, RES

K = B.K_CTX


def run(tag):
    out = {}
    for name in CONDS:
        d = load(tag, name)
        idx = np.arange(len(d["n_fut"]))
        bt = batch(d, idx, "pi_est")
        res = {}
        for ref, (L, T) in {"B0_ballistic": (d["rad"], d["T_hat"]), "Rsim_est": (d["rad"], d["T_hat"]),
                            "Rsim_true": (d["r_px"], d["T"])}.items():
            Lt, Tt = torch.as_tensor(L, dtype=torch.float32), torch.as_tensor(T, dtype=torch.float32)
            P, W, Hb, hf, a = M.gauge_frame(bt["cen"], bt["box"], bt["act"], Lt, Tt)
            p, v = M.init_state(P, hf, K)
            p, v, W, Hb, hf, a = (x.double().numpy() for x in (p, v, W, Hb, hf, a))
            nmax = int(bt["n_fut"].max())
            if ref == "B0_ballistic":
                pr = np.zeros((len(idx), nmax, 2)); pp, vv = p.copy(), v.copy()
                for k in range(nmax):
                    vv = vv + a[:, K - 1 + k]
                    pp = pp + vv * hf[:, None] + 0.5 * np.stack([0 * hf, -hf ** 2], -1)
                    vv = vv + np.stack([0 * hf, -hf], -1)
                    pr[:, k] = pp
            else:
                pic = d["pic"] if ref == "Rsim_true" else np.zeros(len(idx))
                act = a[:, K - 1:K - 1 + nmax + 1]
                pr = B.simulate(p, v, W, Hb, hf, act, nmax + 1, pic)[:, 1:]
            pr = torch.as_tensor(pr, dtype=torch.float32)
            x = bt["box"][:, None, 0] + Lt[:, None] * pr[..., 0]
            y = bt["box"][:, None, 3] - Lt[:, None] * pr[..., 1]
            e = (((torch.stack([x, y], -1) - bt["xy"]) ** 2).sum(-1) / torch.as_tensor(d["r_px"], dtype=torch.float32)[:, None] ** 2)
            e = torch.sqrt((e * bt["mask"]).sum(1) / bt["mask"].sum(1)).numpy()
            res[ref] = float(np.median(e))
        out[name] = res
        print(tag, name, {k: round(v, 3) for k, v in res.items()})
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(os.path.join(RES, f"{tag}_reference.json"), "w"), indent=1)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "grav")
