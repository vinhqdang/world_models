"""G2 benchmark v2: per-context errors of trained checkpoints on every test condition, with test-time-striding variants
(review B-1), and the reference predictors (R-sim floor, B0). Usage:
    python eval2.py ref SCENE                 # floors: R-sim (true gauge), R-sim (estimated gauge), B0; per context
    python eval2.py PATTERN                   # every checkpoint in results2/weights matching PATTERN (glob)
Writes results2/err/<checkpoint>.npz with keys '<cond>|<variant>' (per-context RMS error in true radii) and
'<cond>|b' (stride used), and results2/err/ref_<scene>.npz."""
import os, sys, glob
import numpy as np
import torch
import box2d as B
import models_g2 as M
from ev2 import load_test, load_net, eval_variant, CONDS, C0, K, RES2, transformed_predict, rms_err
from train2 import METHODS

ERR = os.path.join(RES2, "err")
TTS_KINDS = ("raw", "rawg", "rawc", "pix", "len")


def ref(scene):
    out = {}
    for cond in list(CONDS) + ["val"]:
        d = load_test(scene, cond)
        n = len(d["n_fut"]); idx = np.arange(n)
        Nmax = int(d["n_fut"].max())
        for name, (L, T) in {"Rsim": (d["r_px"], d["T"]), "Rsim_est": (d["rad"], d["T_hat"]), "B0": (d["rad"], d["T_hat"])}.items():
            t = lambda x: torch.as_tensor(np.asarray(x, np.float64))
            sl = slice(C0, C0 + K + Nmax)
            P, W, Hb, hf, a = M.gauge_frame(t(d["cen"][:, sl]), t(d["box"]), t(d["actpx"][:, sl]), t(L), t(T))
            p, v = M.init_state(P, hf, K)
            p, v, W, Hb, hf, a = (x.numpy() for x in (p, v, W, Hb, hf, a))
            if name == "B0":
                pr = np.zeros((n, Nmax, 2)); pp, vv = p.copy(), v.copy()
                for k in range(Nmax):
                    vv = vv + a[:, K - 1 + k]
                    pp = pp + vv * hf[:, None] + 0.5 * np.stack([0 * hf, -hf ** 2], -1)
                    vv = vv + np.stack([0 * hf, -hf], -1)
                    pr[:, k] = pp
            else:
                pic = d["pic"] if name == "Rsim" else np.zeros(n)
                pr = B.simulate(p, v, W, Hb, hf, a[:, K - 1:K + Nmax], Nmax + 1, pic)[:, 1:]
            x = d["box"][:, None, 0] + np.asarray(L)[:, None] * pr[..., 0]
            y = d["box"][:, None, 3] - np.asarray(L)[:, None] * pr[..., 1]
            out[f"{cond}|{name}"] = rms_err(np.stack([x, y], -1), d, idx).astype(np.float32)
        out[f"{cond}|gauge_ok"] = d["gauge_ok"]
        out[f"{cond}|dT"] = (d["T_hat"] / d["T"] - 1).astype(np.float32)
        out[f"{cond}|dr"] = (d["rad"] / d["r_px"] - 1).astype(np.float32)
        print(scene, cond, {k.split('|')[1]: round(float(np.median(v)), 3) for k, v in out.items() if k.startswith(cond + "|") and k.split('|')[1] in ("Rsim", "Rsim_est", "B0")}, flush=True)
    os.makedirs(ERR, exist_ok=True)
    np.savez(os.path.join(ERR, f"ref_{scene}.npz"), **out)


def eval_ckpt(path, test_scene=None, conds=None):
    name = os.path.basename(path)[:-3]
    outp = os.path.join(ERR, name + (f"@{test_scene}" if test_scene else "") + ".npz")
    if os.path.exists(outp):
        return
    scene, method = name.split("_")[0], name.split("_")[1]
    scene = test_scene or scene
    kind = METHODS[method][0]
    net = load_net(method, path)
    out = {}
    for cond in (conds or list(CONDS) + ["val"]):
        try:
            d = load_test(scene, cond)
        except FileNotFoundError:          # E2 has no separate validation cache
            continue
        final = name.endswith("_c6000") or name.endswith("_c24000")
        variants = ["std"] + (["tts", "ttsL", "ttsz"] if kind in TTS_KINDS and cond != "val" and final else [])
        for v in variants:
            e, b = eval_variant(net, kind, d, v)
            out[f"{cond}|{v}"] = e.astype(np.float32)
            if v != "std":
                out[f"{cond}|b"] = b
    os.makedirs(ERR, exist_ok=True)
    np.savez(outp, **out)
    print(name, {k: round(float(np.median(v)), 3) for k, v in out.items() if not k.endswith("|b")}, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "ref":
        ref(sys.argv[2])
    else:
        ts = sys.argv[2] if len(sys.argv) > 2 else None           # test-scene override, e.g. gravG3 (noise sweep)
        for p in sorted(glob.glob(os.path.join(RES2, "weights", sys.argv[1]))):
            eval_ckpt(p, ts)
