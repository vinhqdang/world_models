"""Merge the rendered E2 training halves (mj_render.py train ... 41 / 42) into cache/mjr_train.npz."""
import numpy as np
from data_g2 import OUT
a, b = (dict(np.load(f"{OUT}/mjr_train_s{s}.npz")) for s in (41, 42))
NF = max(a["cen"].shape[1], b["cen"].shape[1])
def pad(x, zero=False):
    if x.ndim < 2 or x.shape[1] == NF:
        return x
    tail = np.zeros_like(x[:, -1:]) if zero else x[:, -1:]
    return np.concatenate([x, np.repeat(tail, NF - x.shape[1], 1)], 1)
out = {}
for k in a:
    if a[k].ndim >= 2 and k not in ("box", "box_true"):
        out[k] = np.concatenate([pad(a[k], k == "actpx"), pad(b[k], k == "actpx")])
    else:
        out[k] = np.concatenate([a[k], b[k]])
np.savez(f"{OUT}/mjr_train.npz", **out)
print({k: v.shape for k, v in out.items()}, "box finite", np.isfinite(out["box"]).all(1).mean())
