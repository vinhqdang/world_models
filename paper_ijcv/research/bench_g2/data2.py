"""G2 benchmark v2 data (DESIGN_G2.md v2, Sections 6.1 and 10). Builds every E1/E1d cache used by the v2 tables from
fixed data seeds, with the refined gauge estimator (review M-4, S-12).

Test episodes (v2) carry a pre-context of K-1 = 11 observed frames, so that every clip has 2K-1 = 23 observed frames:
    frames 0..10  pre-context (seen only by the TTS-long reference)
    frames 11..22 the standard K = 12-frame context (seen by every method; the gauge is estimated here)
    frames 23..   the future (N = ceil(8 T*) frames)
The standard context starts at a fresh state drawn from the v1 law; the pre-context is its simulated past (time-reversed
simulation), so the standard context has the same distribution as in v1 at every T*. The context end (frame 22) is even
and every impulse sits on an even frame, so stride-2 test-time resampling of the clip is exact for actions (review B-1).
The context impulse is on a global frame in {12, 14, 16, 18}.

Usage: python data2.py [grav|drag|wide|all] [n_te]
"""
import os, sys, time
import numpy as np
import box2d as B
from data_g2 import OUT, px_actions, gauge_with_fallback

K = B.K_CTX
C0 = K - 1                      # first frame of the standard context in v2 test caches
TRAIN_BOX = (0.8, 1.25)
WIDE_BOX = (0.4, 2.5)           # review S-2: covers every test condition
CONDS = {"ID": (1, 1, 1), "Z-": (1, .4, 1), "Z+": (1, 2.5, 1), "F-": (1, 1, .4), "F+": (1, 1, 2.5),
         "L-": (.4, 1, 1), "L+": (2.5, 1, 1)}
T_FALLBACK = B.F0 * np.sqrt(B.R0 / B.G)     # 2.5 frames, the training-median T*
SEEDS = {"grav": 2000, "drag": 2100, "wide": 2200}


def sample_test_episodes(n, rng, lam, s, f, drag):
    """v2 test episodes: the standard context starts at a fresh state (same law as v1 and as the training sampler), and
    the K-1 pre-context frames are produced by simulating *backwards* in time from that state (velocity reversed,
    restitution 1/e, drag sign reversed), so the pre-context is a physically consistent past of the same trajectory and
    the distribution of the standard context does not depend on T* (C6)."""
    r_px, T, pic = B.derived(lam, s, f, drag)
    W = rng.uniform(8, 11, n); Hb = rng.uniform(8, 11, n)
    p0 = np.stack([rng.uniform(1.5, W - 1.5), rng.uniform(2.5, Hb - 1.5)], -1)
    ang = rng.uniform(0, 2 * np.pi, n); sp = rng.uniform(0.5, 2.5, n)
    v0 = np.stack([sp * np.cos(ang), sp * np.sin(ang)], -1)
    hf = 1.0 / T
    n_fut = np.ceil(B.TAU_H * T).astype(int)
    n_fwd = K + n_fut
    NF = int(n_fwd.max())
    act = np.zeros((n, NF, 2))
    for i in range(n):
        ks = [rng.choice([1, 3, 5, 7])] + list(rng.integers(K, n_fwd[i] - 1, size=2))
        for k in ks:
            k = int(k)
            k = k - (k % 2) + 1 if k % 2 == 0 else k      # odd forward index = even global frame (global = k + K - 1)
            if k >= n_fwd[i] - 1:
                k -= 2
            a = rng.uniform(0, 2 * np.pi); m = rng.uniform(0.5, 2.0)
            act[i, k] += m * np.array([np.cos(a), np.sin(a)])
    fwd = B.simulate(p0, v0, W, Hb, hf, act, NF, pic)
    back = B.simulate(p0, -v0, W, Hb, hf, np.zeros((n, K, 2)), K, -pic, e=1.0 / B.E_REST)
    # with restitution 1/e the past can gain energy without bound (reverse Zeno); such pasts (a few % at T* = 1, none at
    # T* > 2.5) are replaced by a constant dummy and flagged; TTS-long then falls back to TTS on the standard context
    pre_ok = (np.isfinite(back).all((1, 2)) & (back[..., 0] >= 1 - 1e-6).all(1) & (back[..., 0] <= W[:, None] - 1 + 1e-6).all(1)
              & (back[..., 1] >= 1 - 1e-6).all(1) & (back[..., 1] <= Hb[:, None] - 1 + 1e-6).all(1)
              & (np.abs(np.diff(back, axis=1)).max((1, 2)) < 10 * hf))
    back = np.where(pre_ok[:, None, None], back, p0[:, None, :])
    pos = np.concatenate([back[:, :0:-1], fwd], 1)                # frames 0..K-2 = past, K-1.. = forward
    actg = np.concatenate([np.zeros((n, K - 1, 2)), act], 1)
    return dict(pos=pos, act=actg, W=W, Hb=Hb, r_px=r_px, T=T, pic=pic, hf=hf, n_fut=n_fut, n_tot=n_fwd + K - 1,
                lam=lam, s=s, f=f, pre_ok=pre_ok)


def build(n, rng, lam, s, f, drag, extra, test, sigma=0.02):
    if test:
        ep = sample_test_episodes(n, rng, lam, s, f, drag)
    else:
        ep = B.sample_episodes(n, rng, lam, s, f, drag=drag, extra_frames_factor=extra)
    xy, box = B.to_px(ep)
    cen, rad = B.render_and_track(xy, ep["r_px"], rng, sigma=sigma)
    actpx = px_actions(ep)
    c0 = C0 if test else 0
    sl = slice(c0, c0 + K)
    r_hat, T_hat, ok = gauge_with_fallback(cen[:, sl], actpx[:, sl], rad[:, sl], T_fallback=T_FALLBACK)
    n_tot = ep["n_tot"] + (0 if not test else 0)
    return dict(cen=cen.astype(np.float32), xy=xy.astype(np.float32), box=box.astype(np.float32),
                actpx=actpx.astype(np.float32), rad=r_hat.astype(np.float32), T_hat=T_hat.astype(np.float32),
                gauge_ok=ok, r_px=ep["r_px"], T=ep["T"], n_fut=ep["n_fut"], n_tot=n_tot, c0=np.full(n, c0),
                lam=ep["lam"], s=ep["s"], f=ep["f"], pic=ep["pic"], radtrk=rad.astype(np.float32),
                pre_ok=ep.get("pre_ok", np.ones(n, bool)))


def train_set(tag, n_tr=4000):
    drag = tag == "drag"
    rng = np.random.default_rng(SEEDS[tag])
    lo, hi = np.log(WIDE_BOX if tag == "wide" else TRAIN_BOX)
    u = lambda: np.exp(rng.uniform(lo, hi, n_tr))
    tr = build(n_tr, rng, u(), B.S0 * u(), B.F0 * u(), drag, extra=2.0, test=False)
    np.savez(os.path.join(OUT, f"v2{tag}_train.npz"), **tr)
    return tr


def test_sets(tag, n_te=500):
    drag = tag == "drag"
    rng = np.random.default_rng(SEEDS[tag] + 50)
    for name, (l, sf, ff) in CONDS.items():
        one = np.ones(n_te)
        te = build(n_te, rng, l * one, B.S0 * sf * one, B.F0 * ff * one, drag, extra=1.0, test=True)
        np.savez(os.path.join(OUT, f"v2{tag}_{name}.npz"), **te)
        print(tag, name, "gauge ok", te["gauge_ok"].mean().round(3), "median |T_hat/T-1|",
              np.median(np.abs(te["T_hat"] / te["T"] - 1)).round(4), flush=True)
    # validation set of the training law (model selection / ID validation error for the SOD zoo, review B-2)
    lo, hi = np.log(TRAIN_BOX)
    u = lambda: np.exp(rng.uniform(lo, hi, n_te))
    te = build(n_te, rng, u(), B.S0 * u(), B.F0 * u(), drag, extra=1.0, test=True)
    np.savez(os.path.join(OUT, f"v2{tag}_val.npz"), **te)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    n_te = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    t0 = time.time()
    for tag in (["grav", "drag", "wide"] if what == "all" else [what]):
        train_set(tag)
        if tag != "wide":
            test_sets(tag, n_te)
        print(tag, f"done {time.time()-t0:.0f} s", flush=True)
