"""Step 0b (review S-10): pixel-level gauge gate on E1 frames.
Two learned heads, trained on the training law only (zoom-augmented crops), CPU, one thread:
  (a) 'loc': a small CNN reads a 32x32 crop of each frame (crop placed at the integer detection = rounded true centre
      plus U{-1,0,1} jitter, i.e. integer-level detection only) and regresses the sub-pixel centre and log radius; the
      frozen v2 gauge fit (gauge2.estimate_gauge_v2) is applied to the learned track.  This is the pixel front end that a
      frame-level pi-WM would use.
  (b) 'direct': a CNN over the K crops plus their integer offsets regresses log T* directly (end-to-end gauge head).
Gate (DESIGN_G2.md v2, Step 0b): median |T*_head / T* - 1| <= 2% at ID, Z+, L+ (others reported).
Writes results2/pixel_gauge.json. Usage: python pixel_gauge.py [steps_loc] [steps_direct]"""
import os, sys, json, time
import numpy as np
import torch
import torch.nn as nn
import box2d as B
from data2 import OUT, CONDS, C0, K, T_FALLBACK
from gauge2 import gauge_v2_with_fallback
from train2 import RES2

S = 32


def render_crops(xy, r, rng, sigma=0.02, ss=4, jitter=True):
    """xy (m, 2) true centres px, r (m,) radii px -> crops (m, S, S) float32, origins (m, 2) (crop pixel (0,0) corner)."""
    m = len(r)
    org = np.round(xy).astype(int) - S // 2 + (rng.integers(-1, 2, (m, 2)) if jitter else 0)
    g = (np.arange(S * ss) + 0.5) / ss
    gx = org[:, 0:1] + g[None]; gy = org[:, 1:2] + g[None]
    dx2 = (gx - xy[:, 0:1]) ** 2; dy2 = (gy - xy[:, 1:2]) ** 2
    img = (dy2[:, :, None] + dx2[:, None, :] <= (r * r)[:, None, None]).astype(np.float32)
    img = img.reshape(m, S, ss, S, ss).mean((2, 4))
    img = img + rng.normal(0, sigma, img.shape).astype(np.float32)
    img = np.clip(np.round(img * 255), 0, 255) / 255.0
    return img.astype(np.float32), org


class Loc(nn.Module):
    def __init__(s):
        super().__init__()
        s.c = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.SiLU(), nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
                            nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.SiLU(), nn.MaxPool2d(2),
                            nn.Conv2d(64, 64, 3, padding=1), nn.SiLU(), nn.AdaptiveAvgPool2d(4), nn.Flatten(),
                            nn.Linear(64 * 16, 128), nn.SiLU(), nn.Linear(128, 3))
        yy, xx = torch.meshgrid(torch.arange(S) + 0.5, torch.arange(S) + 0.5, indexing="ij")
        s.register_buffer("coords", torch.stack([xx, yy]) / S - 0.5)

    def forward(s, img):
        x = torch.cat([img[:, None], s.coords.expand(len(img), -1, -1, -1)], 1)
        # residual on the intensity centroid of the crop (a classical prior the network corrects)
        w = img.clamp(min=0)
        w = torch.where(w > 0.1, w, torch.zeros_like(w))
        m = w.sum((1, 2)).clamp(min=1e-3)
        cx = (w * (s.coords[0] + 0.5) * S).sum((1, 2)) / m; cy = (w * (s.coords[1] + 0.5) * S).sum((1, 2)) / m
        o = s.c(x)
        return torch.stack([cx + 0.5 * torch.tanh(o[:, 0]), cy + 0.5 * torch.tanh(o[:, 1]),
                            0.5 * torch.log(m / np.pi) + 0.1 * o[:, 2]], -1)


def train_loc(steps, rng, bs=128):
    net = Loc(); opt = torch.optim.Adam(net.parameters(), 1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for it in range(steps):
        r = 3.7 * np.exp(rng.uniform(np.log(0.8 * 0.5), np.log(1.25 * 2.0), bs))       # training law x zoom aug
        xy = rng.uniform(40, 88, (bs, 2))
        img, org = render_crops(xy, r, rng)
        tgt = torch.as_tensor(np.concatenate([xy - org, np.log(r)[:, None]], 1), dtype=torch.float32)
        out = net(torch.as_tensor(img))
        l = ((out[:, :2] - tgt[:, :2]) ** 2).sum(-1).mean() * 100 + ((out[:, 2] - tgt[:, 2]) ** 2).mean() * 100
        opt.zero_grad(); l.backward(); opt.step(); sch.step()
    return net


class Direct(nn.Module):
    """log T* from the K crops (shared per-frame encoder) and the integer crop origins."""
    def __init__(s):
        super().__init__()
        s.enc = Loc()
        s.h = nn.Sequential(nn.Linear(K * 5, 256), nn.SiLU(), nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 2))

    def forward(s, img, org, act):
        n = img.shape[0]
        z = s.enc(img.reshape(n * K, S, S)).reshape(n, K, 3)
        pos = z[..., :2] + org
        r = torch.exp(z[..., 2]).median(1).values
        p = (pos - pos[:, -1:]) / r[:, None, None]
        a = act / r[:, None, None]
        o = s.h(torch.cat([p, a, z[..., 2:] - z[:, :1, 2:]], -1).reshape(n, -1))
        return o[:, 0] + torch.log(r)             # log T* (frames): network predicts log(T*/r) + log r


def clip_crops(d, idx, rng):
    sl = slice(C0, C0 + K)
    xy = d["xy"][idx][:, sl].reshape(-1, 2); r = np.repeat(d["r_px"][idx], K)
    img, org = render_crops(xy, r, rng)
    return img.reshape(len(idx), K, S, S), org.reshape(len(idx), K, 2), xy.reshape(len(idx), K, 2)


def main():
    steps_loc = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    steps_dir = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    torch.set_num_threads(1); torch.manual_seed(0); rng = np.random.default_rng(0)
    res = {}
    t0 = time.time()
    loc = train_loc(steps_loc, rng)
    res["loc_train_s"] = time.time() - t0
    # (b) direct head on training-law clips (v2 val law, fresh episodes from the training cache)
    tr = dict(np.load(f"{OUT}/v2grav_train.npz"))
    t1 = time.time()
    dnet = Direct(); dnet.enc.load_state_dict(loc.state_dict())
    opt = torch.optim.Adam(dnet.parameters(), 3e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps_dir)
    n = len(tr["T"])
    for it in range(steps_dir):
        idx = rng.choice(n, 32, replace=False)
        st = rng.integers(0, 12, 32)
        xy = np.stack([tr["xy"][i, s:s + K] for i, s in zip(idx, st)])
        act = np.stack([tr["actpx"][i, s:s + K] for i, s in zip(idx, st)])
        r = np.repeat(tr["r_px"][idx], K)
        img, org = render_crops(xy.reshape(-1, 2), r, rng)
        out = dnet(torch.as_tensor(img.reshape(32, K, S, S)), torch.as_tensor(org.reshape(32, K, 2), dtype=torch.float32),
                   torch.as_tensor(act, dtype=torch.float32))
        l = ((out - torch.log(torch.as_tensor(tr["T"][idx], dtype=torch.float32))) ** 2).mean()
        opt.zero_grad(); l.backward(); opt.step(); sch.step()
    res["direct_train_s"] = time.time() - t1
    loc.eval(); dnet.eval()
    erng = np.random.default_rng(1)
    for cond in CONDS:
        d = dict(np.load(f"{OUT}/v2grav_{cond}.npz"))
        idx = np.arange(len(d["T"]))
        img, org, xy = clip_crops(d, idx, erng)
        with torch.no_grad():
            z = loc(torch.as_tensor(img.reshape(-1, S, S))).numpy().reshape(len(idx), K, 3)
            ld = dnet(torch.as_tensor(img), torch.as_tensor(org, dtype=torch.float32),
                      torch.as_tensor(d["actpx"][:, C0:C0 + K])).numpy()
        cen = z[..., :2] + org; rad = np.exp(z[..., 2])
        r_, T_, ok = gauge_v2_with_fallback(cen, d["actpx"][:, C0:C0 + K], rad, d["box"], T_FALLBACK)
        dT = np.abs(T_ / d["T"] - 1); dTd = np.abs(np.exp(ld) / d["T"] - 1)
        dTc = np.abs(d["T_hat"] / d["T"] - 1)
        res[cond] = dict(loc_err_px=float(np.sqrt(((cen - xy) ** 2).sum(-1)).mean()),
                         classical_err_px=float(np.sqrt(((d["cen"][:, C0:C0 + K] - xy) ** 2).sum(-1)).mean()),
                         loc_radius_bias=float(np.median(np.median(rad, 1) / d["r_px"] - 1)),
                         loc_gauge_ok=float(ok.mean()), loc_median_dT=float(np.median(dT[ok])),
                         loc_median_dT_all=float(np.median(dT)),
                         direct_median_dT=float(np.median(dTd)), direct_p90_dT=float(np.quantile(dTd, .9)),
                         classical_median_dT=float(np.median(dTc)))
        print(cond, {k: round(v, 4) for k, v in res[cond].items()}, flush=True)
    res["gate_loc"] = all(res[c]["loc_median_dT_all"] <= 0.02 for c in ("ID", "Z+", "L+"))
    res["gate_direct"] = all(res[c]["direct_median_dT"] <= 0.02 for c in ("ID", "Z+", "L+"))
    res["total_s"] = time.time() - t0
    print(res["gate_loc"], res["gate_direct"], res["total_s"])
    json.dump(res, open(os.path.join(RES2, "pixel_gauge.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
