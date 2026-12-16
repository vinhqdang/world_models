"""Finalise rendered E2 caches: (1) a box edge that the detector could not measure is filled by symmetry about the image
centre (the camera is centred on the arena by construction); clips with an unrecoverable box are dropped from training
and counted in the test sets (kept, with the symmetric fill); (2) the gauge used downstream is the frozen v2 estimator."""
import glob
import numpy as np
from data_g2 import OUT
IMG = 96
for f in sorted(glob.glob(f"{OUT}/mjr_*.npz")):
    if "_s4" in f:
        continue
    d = dict(np.load(f))
    if "T_hat_v1" not in d:
        d["T_hat_v1"], d["gauge_ok_v1"] = d["T_hat"], d["gauge_ok"]
        d["T_hat"], d["gauge_ok"] = d["T_hat2"], d["gauge_ok2"]
    b = d["box"].copy()
    for i, j in ((0, 2), (1, 3)):
        b[:, i] = np.where(np.isnan(b[:, i]), IMG - b[:, j], b[:, i])
        b[:, j] = np.where(np.isnan(b[:, j]), IMG - b[:, i], b[:, j])
    bad = ~np.isfinite(b).all(1)
    d["box"] = b.astype(np.float32)
    if "train" in f and bad.any():
        d = {k: (v[~bad] if v.shape[:1] == bad.shape else v) for k, v in d.items()}
    np.savez(f, **d)
    print(f.split("/")[-1], "unrecoverable box", int(bad.sum()), "gauge ok v2", round(float(d["gauge_ok"].mean()), 3))
