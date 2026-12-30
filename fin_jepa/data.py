"""Split storage, valid sequence starts, and the batch plan shared by all arms.

batch_plan(seed, step) depends only on (seed, step), never on the arm, so arms A, B and C
see the same sequences and the same warp draws at every step.
"""
import os

import numpy as np
import torch

from config import SEQ_LEN, SEQ_STARTS, WARP_KNOTS, WARP_STRENGTH, VIEW_LEN
from warp import make_model_views


def seq_starts(valid, rowwin):
    """Rows that start a fully valid 13-window sequence (same day and ticker by layout)."""
    R = len(valid)
    c = np.concatenate([[0], np.cumsum(valid.astype(np.int64))])
    r = np.arange(R)
    end = np.minimum(r + SEQ_LEN, R)
    cnt = c[end] - c[r]
    ok = (rowwin.astype(np.int64) < SEQ_STARTS) & (r + SEQ_LEN <= R) & (cnt == SEQ_LEN)
    return np.nonzero(ok)[0].astype(np.int64)


class SplitStore:
    """One split's arrays. The 2-second rows stay on disk unless on_device is True."""

    def __init__(self, data_dir, split, device="cpu", on_device=False, chunk=20000):
        d = data_dir
        self.x = np.load(os.path.join(d, f"{split}_x.npy"), mmap_mode="r")
        self.info = np.load(os.path.join(d, f"{split}_info.npy"))
        self.tgt = np.load(os.path.join(d, f"{split}_tgt.npy"))
        self.valid = np.load(os.path.join(d, f"{split}_valid.npy"))
        self.rowday = np.load(os.path.join(d, f"{split}_rowday.npy"))
        self.rowwin = np.load(os.path.join(d, f"{split}_rowwin.npy"))
        self.R = self.x.shape[0]
        self.device = torch.device(device)
        self.on_device = bool(on_device) and self.device.type == "cuda"
        self.valid_starts = seq_starts(self.valid, self.rowwin)
        self.xt = None
        if self.on_device:
            self.xt = torch.empty(self.x.shape, dtype=torch.float16, device=self.device)
            for i in range(0, self.R, chunk):
                j = min(self.R, i + chunk)
                self.xt[i:j] = torch.from_numpy(np.ascontiguousarray(self.x[i:j])).to(self.device)

    def rows_x(self, rows):
        """(n, 450, 9) float16 tensor for row indices (on device if the store is on device)."""
        if self.xt is not None:
            return self.xt[torch.as_tensor(rows, device=self.device)]
        return torch.from_numpy(np.asarray(self.x[rows]))


def batch_plan(seed, step, valid_starts, n_seq, n_views, n_knots=WARP_KNOTS):
    """Sequence starts (n_seq,) and warp noise (n_seq*13*n_views, n_knots-1) for one step."""
    r = np.random.default_rng([seed, 1, step])
    starts = valid_starts[r.integers(0, len(valid_starts), size=n_seq)]
    r2 = np.random.default_rng([seed, 2, step])
    noise = r2.uniform(-1.0, 1.0, size=(n_seq * SEQ_LEN * n_views, n_knots - 1))
    return starts, noise


def make_batch(store, starts, noise, device, strength=WARP_STRENGTH, knots=WARP_KNOTS):
    """Warped, normalised views for every window of the sequences, two views each.

    Returns views (n_seq*13*2, 9, 128), info (same, 8) and the row indices (n_seq*13,).
    View j of window i is index 2*i + j.
    """
    rows = (starts[:, None] + np.arange(SEQ_LEN)[None, :]).reshape(-1)
    x = store.rows_x(rows).repeat_interleave(2, dim=0).to(device=device, dtype=torch.float32)
    nz = torch.as_tensor(noise, dtype=torch.float64, device=device)
    views = make_model_views(x, nz, VIEW_LEN, knots, strength)
    info = torch.as_tensor(store.info[rows], device=device).repeat_interleave(2, dim=0)
    return views, info, rows


def unwarped_views(x, info, device):
    """Probe views: no warp, same normalisation. x is (n, 450, 9) float16 or float32."""
    zeros = torch.zeros(x.shape[0], WARP_KNOTS - 1, dtype=torch.float64, device=device)
    views = make_model_views(x.to(device=device, dtype=torch.float32), zeros, VIEW_LEN, WARP_KNOTS, 0.0)
    return views, torch.as_tensor(info, device=device)
