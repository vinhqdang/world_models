"""Validate the edge-ramp blur-length estimator: re-blur real Physics-IQ frames by a known line kernel
and estimate L.  usage: python -I val_blur.py BENCH_DIR VIDEO..."""
import sys, numpy as np, cv2
sys.path.insert(0, sys.argv[1]); import bkc_real as B
rng = np.random.default_rng(0)
R = []
for f in sys.argv[2:]:
    F = B.read(f); img = B.lin(F[0]); h, w = img.shape
    for L in [0, 2, 4, 8, 12]:
        e = []
        for t in range(5):
            ang = rng.uniform(0, np.pi); k = B.line_kernel(L, ang)
            im = img if k is None else cv2.filter2D(img, -1, k)
            y0, x0 = rng.integers(0, h - 150), rng.integers(0, w - 200)
            m = np.zeros_like(img, bool); m[y0:y0+150, x0:x0+200] = True
            e.append(B.blur_len_edge(im, m, ang))
        R += [(L, x) for x in e]
R = np.array(R); ok = np.isfinite(R[:, 1])
from scipy.stats import spearmanr
print("valid frac", ok.mean(), "spearman", spearmanr(R[ok, 0], R[ok, 1])[0])
for L in [0, 2, 4, 8, 12]:
    m = ok & (R[:, 0] == L); print(L, "median est", np.median(R[m, 1]), "IQR", np.percentile(R[m, 1], [25, 75]))
