"""B2: BKC on real Physics-IQ test clips vs released generated continuations (Cosmos3-Super, Kandinsky-WM).
Run with python -I (inputs are untrusted downloaded videos).  usage: python -I bkc_real.py EXT_DIR OUT_JSON
Per clip: frames decoded by ffmpeg at 360p gray, inverse-sRGB linearised. For sampled frame pairs:
Farneback flow -> moving mask (|flow| > 1 px) -> dominant direction and displacement d (median |flow|);
blur extent L by edge-ramp widths: (median 10-90% width of strong edges in the dilated moving region whose
normal is along the motion - that of edges across it) / 0.8. (The isotropy estimator blur_len failed
validation on real frames and is kept only for the record.) rho = L / d. Clip scores: dispersion (MAD/median) of rho, of L,
of d; median rho; median L; mean motion."""
import sys, os, json, subprocess
import numpy as np
import cv2

H = 360
STRIDE = 3
LC = np.array([0, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25])


def read(path):
    cmd = ['ffmpeg', '-v', 'error', '-i', path, '-vf', f'scale=-2:{H}', '-f', 'rawvideo', '-pix_fmt', 'gray', '-']
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    w = int(round(len(raw) / H))  # placeholder, fixed below
    p = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height',
                        '-of', 'csv=p=0', path], capture_output=True, text=True).stdout.strip().split(',')
    W0, H0 = int(p[0]), int(p[1])
    w = int(round(W0 * H / H0 / 2) * 2)
    n = len(raw) // (w * H)
    return np.frombuffer(raw[:n * w * H], np.uint8).reshape(n, H, w)


def lin(x):
    x = x.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def line_kernel(L, ang):
    if L < 0.5:
        return None
    n = int(np.ceil(L)) + 2
    n += (n + 1) % 2
    k = np.zeros((n * 4, n * 4), np.float32)
    c = n * 2 - 0.5
    for s in np.linspace(-L / 2, L / 2, int(L * 16) + 2):
        x = c + 4 * s * np.cos(ang); y = c + 4 * s * np.sin(ang)
        k[int(round(y)), int(round(x))] += 1.0
    k = cv2.resize(k, (n, n), interpolation=cv2.INTER_AREA)
    return k / k.sum()


def blur_len(img, mask, ang):
    """Smallest Lc (perpendicular line blur) equalising parallel/perpendicular gradient energy in mask."""
    ux, uy = np.cos(ang), np.sin(ang)
    prev = None
    for Lc in LC:
        k = line_kernel(Lc, ang + np.pi / 2)
        im = img if k is None else cv2.filter2D(img, -1, k)
        gx = cv2.Sobel(im, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(im, cv2.CV_32F, 0, 1, ksize=3)
        gp = gx * ux + gy * uy; gq = -gx * uy + gy * ux
        r = (gq[mask] ** 2).sum() / ((gp[mask] ** 2).sum() + 1e-12)  # perp/par energy, >1 if blurred along par
        if r <= 1:
            if prev is None:
                return 0.0
            Lp, rp = prev
            return float(Lp + (Lc - Lp) * (rp - 1) / (rp - r + 1e-12))
        prev = (Lc, r)
    return float(LC[-1])


def disp(x):
    x = np.asarray(x)
    if len(x) < 3:
        return np.nan
    m = np.median(x)
    return float(np.median(np.abs(x - m)) / (abs(m) + 1e-9))


def clip(path):
    F = read(path)
    G = lin(F)
    rows = []
    for k in range(0, len(F) - 1, STRIDE):
        flow = cv2.calcOpticalFlowFarneback(F[k], F[k + 1], None, 0.5, 4, 21, 3, 7, 1.5, 0)
        mag = np.linalg.norm(flow, axis=-1)
        mask = mag > 1.0
        if mask.sum() < 300:
            continue
        mask = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        if mask.sum() < 200:
            continue
        emask = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        fx, fy = np.median(flow[..., 0][mask]), np.median(flow[..., 1][mask])
        d = float(np.median(mag[mask]))
        ang = float(np.arctan2(fy, fx))
        L = blur_len_edge(G[k], emask, ang)
        if not np.isfinite(L):
            continue
        rows.append((k, d, L, int(mask.sum())))
    if len(rows) < 3:
        return dict(n=len(rows), moving=False)
    a = np.array(rows, float)
    d, L = a[:, 1], a[:, 2]
    rho = L / d
    return dict(n=len(rows), moving=True, bkc=disp(rho), L_disp=disp(L), d_disp=disp(d), rho_med=float(np.median(rho)),
                L_med=float(np.median(L)), d_med=float(np.median(d)), frac_L_ge1=float((L >= 1).mean()),
                rows=[list(map(float, r)) for r in rows])


def ramp_widths(img, mask, ang, maxn=400, seed=0):
    """Median 10-90% edge-ramp width (px) of strong edges whose normal is along / across the direction ang."""
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    gm = np.hypot(gx, gy)
    sel = mask & (gm > np.percentile(gm[mask], 90)) if mask.sum() > 50 else mask
    ys, xs = np.nonzero(sel)
    if len(ys) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    if len(ys) > maxn:
        i = rng.choice(len(ys), maxn, replace=False); ys, xs = ys[i], xs[i]
    nx, ny = gx[ys, xs] / gm[ys, xs], gy[ys, xs] / gm[ys, xs]
    c = np.abs(nx * np.cos(ang) + ny * np.sin(ang))
    t = np.linspace(-30, 30, 241)
    X = (xs[:, None] + t[None] * nx[:, None]).astype(np.float32); Y = (ys[:, None] + t[None] * ny[:, None]).astype(np.float32)
    prof = cv2.remap(img, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    out = []
    for p in prof:
        # local step: walk from centre until the profile stops increasing (monotone ramp)
        dp = np.diff(p)
        ci = 120
        lo = ci
        while lo > 0 and dp[lo - 1] > 1e-4 * 0 + 0: lo -= 1
        hi = ci
        while hi < len(dp) and dp[hi] > 0: hi += 1
        a, b = p[lo], p[hi]
        if b - a < 0.02:
            out.append(np.nan); continue
        seg = (p[lo:hi + 1] - a) / (b - a)
        w = (np.searchsorted(seg, 0.9) - np.searchsorted(seg, 0.1)) * (t[1] - t[0])
        out.append(w)
    out = np.array(out)
    par = out[(c > 0.85) & np.isfinite(out)]; per = out[(c < 0.35) & np.isfinite(out)]
    return (float(np.median(par)) if len(par) >= 10 else np.nan, float(np.median(per)) if len(per) >= 10 else np.nan)


def blur_len_edge(img, mask, ang):
    wp, wq = ramp_widths(img, mask, ang)
    if not np.isfinite(wp) or not np.isfinite(wq):
        return np.nan
    return max(0.0, (wp - wq) / 0.8)


if __name__ == '__main__':
    src, out = sys.argv[1], sys.argv[2]
    res = {}
    if os.path.exists(out):
        res = json.load(open(out))
    for f in sorted(os.listdir(src)):
        if not f.endswith('.mp4') or f in res:
            continue
        try:
            res[f] = clip(os.path.join(src, f))
        except Exception as e:  # noqa
            res[f] = dict(error=str(e))
        print(f, {k: v for k, v in res[f].items() if k != 'rows'}, flush=True)
        json.dump(res, open(out, 'w'))
