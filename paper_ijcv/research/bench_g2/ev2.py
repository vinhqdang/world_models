"""G2 benchmark v2: evaluation core shared by eval2.py (errors, test-time striding) and sod2.py (SOD on test clips).

A camera transform of a v2 test clip is (a, b, long): zoom a about the canvas centre, temporal stride b in {1, 2}
(strided frames end at the context end, frame C0 + K - 1 = 22, so impulses on even frames stay exact), and for b = 2
whether the strided context uses the 6 strided frames of the standard 12-frame context (information-matched, 'tts') or
the 12 strided frames of the 23 observed frames ('ttsL', pre-context included; reference only).
"""
import numpy as np
import torch
from scipy.interpolate import CubicSpline
import box2d as B
from train2 import METHODS, make_net, predict_px, make_bt, K, RES2, GATED
from data2 import C0, OUT, CONDS

TSTAR_MAX = 3.5          # largest training T* (frames); TTS stride rule: b = 2 iff T_hat > 3.5 (review B-1)
META = ("rad", "T_hat", "r_px", "T", "s", "f")


def load_test(scene, cond):
    d = np.load(f"{OUT}/{scene if scene.startswith('mj') else 'v2' + scene}_{cond}.npz")
    return {k: d[k] for k in d.files}


def load_net(method, path):
    net = make_net(METHODS[method][0], method in GATED)
    net.load_state_dict(torch.load(path)); net.eval()
    return net


def transformed_predict(net, kind, d, idx, a=1.0, b=1, long=False, a_vec=None):
    """Predict the future of clips idx after transforming them by zoom a (or per-clip a_vec) and stride b.
    Returns predictions mapped back to the original image coordinates at original frame indices `frames`
    (global frame numbers, strided for b = 2), shape (n, J, 2), and the mask (n, J)."""
    n = len(idx)
    av = np.full(n, a) if a_vec is None else a_vec
    c = B.CANVAS / 2
    c0 = int(d["c0"][0])                                     # first standard-context frame (11 in v2 E1, 0 in E2)
    end = c0 + K - 1                                         # context end (global frame 22 in v2 E1)
    n_fut = d["n_fut"][idx]
    if b == 1:
        ctx = np.arange(c0, end + 1)
        Kc = K
    else:
        Kc = K if long else K // 2
        ctx = np.arange(end - 2 * (Kc - 1), end + 1, 2)
    J = n_fut if b == 1 else np.ceil(n_fut / 2).astype(int)
    fut = end + b * np.arange(1, int(J.max()) + 1)
    frames = np.concatenate([ctx, fut])
    F = d["cen"].shape[1]
    fr = np.clip(frames, 0, F - 1)
    cen = c + av[:, None, None] * (d["cen"][idx][:, fr] - c)
    xy = c + av[:, None, None] * (d["xy"][idx][:, fr] - c)
    act = d["actpx"][idx][:, fr] * av[:, None, None] * b
    act[:, :, :] = np.where((frames < F)[None, :, None], act, 0.0)
    box = c + av[:, None] * (d["box"][idx] - c)
    meta = {k: d[k][idx].astype(np.float64).copy() for k in META}
    for k in ("rad", "r_px", "s"):
        meta[k] = meta[k] * av
    for k in ("T_hat", "T", "f"):
        meta[k] = meta[k] / b
    rad = d["rad"][idx].astype(np.float64) * av
    bt = make_bt(cen, xy, act, box, rad, meta, np.zeros(n, int), J, Kc)
    with torch.no_grad():
        pr = predict_px(net, kind, bt).numpy()
    pr = c + (pr - c) / av[:, None, None]
    return pr, bt["mask"].numpy(), fut


def rms_err(pr_full, d, idx):
    """per-context RMS error over the N future frames in true radii; pr_full (n, Nmax, 2) at frames 23.."""
    n_fut = d["n_fut"][idx]
    Nm = pr_full.shape[1]
    c0 = int(d["c0"][0])
    y = d["xy"][idx][:, c0 + K:c0 + K + Nm]
    m = np.arange(Nm)[None] < n_fut[:, None]
    e = (((pr_full - y) ** 2).sum(-1)) / d["r_px"][idx][:, None] ** 2
    e = np.sqrt((e * m).sum(1) / m.sum(1))
    return np.nan_to_num(e, nan=1e3, posinf=1e3)


def strided_to_full(pr_s, fut, d, idx, Kc_knots=3):
    """Cubic-spline interpolation of strided predictions (frames `fut`) through the last observed strided context frames
    onto every future frame 23..22+N (review B-1 rule)."""
    end = int(d["c0"][0]) + K - 1
    n = len(idx)
    Nmax = int(d["n_fut"][idx].max())
    out = np.zeros((n, Nmax, 2))
    kn_ctx = end - 2 * np.arange(Kc_knots - 1, -1, -1)
    for i in range(n):
        J = int(np.ceil(d["n_fut"][idx[i]] / 2))
        t = np.concatenate([kn_ctx, fut[:J]])
        z = np.concatenate([d["cen"][idx[i]][kn_ctx], pr_s[i, :J]], 0)
        cs = CubicSpline(t, z, axis=0)
        out[i] = cs(np.arange(end + 1, end + 1 + Nmax))
    return out


def eval_variant(net, kind, d, variant):
    """variant in {std, tts, ttsL, ttsz}: returns per-context errors (n,) and the stride used per context."""
    n = len(d["n_fut"]); idx = np.arange(n)
    pr, m, fut = transformed_predict(net, kind, d, idx)
    e = rms_err(pr, d, idx)
    bvec = np.ones(n, int)
    if variant == "std":
        return e, bvec
    sel = np.nonzero(d["T_hat"] > TSTAR_MAX)[0]
    av = None
    if variant == "ttsz":
        av_all = 3.7 / d["rad"].astype(np.float64)
        # zoom-only canonicalisation also for b = 1 contexts
        pr1, _, _ = transformed_predict(net, kind, d, idx, a_vec=av_all)
        e = rms_err(pr1, d, idx)
    if len(sel):
        if variant == "ttsL":
            ok = d["pre_ok"][sel].astype(bool) if "pre_ok" in d else np.zeros(len(sel), bool)
            out = np.zeros(len(sel))
            for flag in (True, False):
                s2 = sel[ok == flag]
                if len(s2):
                    ps, _, fut = transformed_predict(net, kind, d, s2, b=2, long=flag)
                    out[ok == flag] = rms_err(strided_to_full(ps, fut, d, s2), d, s2)
            e[sel] = out
        else:
            av = (3.7 / d["rad"][sel].astype(np.float64)) if variant == "ttsz" else None
            ps, _, fut = transformed_predict(net, kind, d, sel, b=2, a_vec=av)
            e[sel] = rms_err(strided_to_full(ps, fut, d, sel), d, sel)
        bvec[sel] = 2
    return e, bvec
