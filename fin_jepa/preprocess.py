"""Turn raw daystore days into per-split 2-second arrays for the experiment.

For each day (sorted), tickers are the 300 smallest sha256(date|ticker) values, stored
in alphabetical order. Each (ticker, window) becomes 450 two-second rows of 9 channels:
prices as basis points from the window's first midpoint (float16), quote sizes as log1p
(float16), volume and count raw and clipped to VOLUME_CLIP (float16). A window is valid when every 1 Hz row has a
finite, positive bid and ask. Invalid windows are zero-filled and flagged in *_valid.npy.

Per window it also stores:
  info (8):   log(price SD / mean) of the unwarped 128-bucket view, mean and log SD of the
              log1p size/volume/count groups, time of day (w/26).
  tgt (8):    0 P = return / relative price SD (primary), 1 return, 2 last-5-min return,
              3 last-5-min / relative SD, 4 log relative spread, 5 log realised vol,
              6 log1p volume, 7 next-window return (NaN if the next window is invalid).

Row r of split s is: day_offset + k*26 + w, with k the ticker's position in the day's
sorted selection and w the window index. Output files, per split s:
  s_x.npy (R,450,9) f16, s_info.npy (R,8) f32, s_tgt.npy (R,8) f32, s_valid.npy (R,) bool,
  s_rowday.npy (R,) i32 (day index within split), s_rowwin.npy (R,) i8; plus index.json.

Usage:
  python -I -B preprocess.py --raw /path/raw --out /path/data [--days 2019-11-01 ...]
"""
import argparse
import hashlib
import io
import json
import os
import sys
import time

import numpy as np
import zstandard

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (N_INFO, N_TICKERS_PER_DAY, PRICE_CHANNELS, ROWS_2S, SEC_PER_WINDOW,  # noqa: E402
                    PRICE_CLIP_BPS, SPLIT_MONTHS, VIEW_LEN, VOLUME_CLIP, WINDOWS_PER_DAY, N_CHANNELS)
from warp import uniform_view_numpy  # noqa: E402

N_TGT = 8


def split_of(day):
    for name, months in SPLIT_MONTHS.items():
        if day[:7] in months:
            return name
    return None


def select_tickers(day, tickers, cap=N_TICKERS_PER_DAY):
    key = lambda t: hashlib.sha256(f"{day}|{t}".encode("utf-8")).hexdigest()  # noqa: E731
    return sorted(sorted(tickers, key=key)[:cap])


def read_meta(day_dir):
    with open(os.path.join(day_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    tickers = list(meta["tickers"])
    if int(meta.get("rows", 23400)) != WINDOWS_PER_DAY * SEC_PER_WINDOW:
        raise ValueError(f"{day_dir}: unexpected row count {meta.get('rows')}")
    return tickers


def read_features(day_dir, n_tickers):
    with open(os.path.join(day_dir, "features.npy.zst"), "rb") as f:
        raw = zstandard.ZstdDecompressor().stream_reader(f).read()
    a = np.load(io.BytesIO(raw), allow_pickle=False)
    del raw
    if a.shape != (n_tickers, N_CHANNELS, WINDOWS_PER_DAY * SEC_PER_WINDOW):
        raise ValueError(f"{day_dir}: features shape {a.shape}")
    return a


def window_block(s):
    """s: (m, 9, 900) float64 1 Hz rows of m valid tickers. Returns per-window arrays."""
    m = s.shape[0]
    bid, ask = s[:, 0], s[:, 4]
    mid1 = (bid + ask) / 2
    ref = mid1[:, 0]
    p = s.reshape(m, N_CHANNELS, ROWS_2S, 2)
    f = np.empty((m, ROWS_2S, N_CHANNELS), dtype=np.float64)
    f[..., 0] = p[:, 0, :, 1]
    f[..., 4] = p[:, 4, :, 1]
    f[..., 5] = np.nan_to_num(p[:, 5, :, 1])
    f[..., 6] = np.nan_to_num(p[:, 6, :, 1])
    vol = np.nan_to_num(p[:, 7]).sum(-1)
    cnt = np.nan_to_num(p[:, 8]).sum(-1)
    f[..., 7] = vol
    f[..., 8] = cnt
    prod = np.nan_to_num(p[:, 1] * p[:, 7]).sum(-1)
    midlast = (f[..., 0] + f[..., 4]) / 2
    f[..., 1] = np.where(vol > 0, prod / np.where(vol > 0, vol, 1.0), midlast)
    hi = np.fmax(p[:, 2, :, 0], p[:, 2, :, 1])
    lo = np.fmin(p[:, 3, :, 0], p[:, 3, :, 1])
    f[..., 2] = np.where(np.isfinite(hi), hi, midlast)
    f[..., 3] = np.where(np.isfinite(lo), lo, midlast)

    # Targets from the 1 Hz midpoints (same definitions as the headroom check).
    ret = np.log(mid1[:, -1] / mid1[:, 0])
    l5 = np.log(mid1[:, -1] / mid1[:, 599])
    m5 = np.log(mid1[:, 4::5])
    rv = np.sqrt((np.diff(m5, axis=1) ** 2).sum(1))
    spr = np.log(np.clip(((ask - bid) / mid1).mean(1), 1e-6, None))
    volsum = np.log1p(np.nansum(s[:, 7], axis=1))

    # Unwarped 128-bucket view in absolute prices: window-level statistics.
    view = uniform_view_numpy(f, VIEW_LEN)
    P = view[:, :, :5].reshape(m, -1)
    mu = P.mean(1)
    sd = P.std(1) + 1e-6
    relsd = sd / mu
    info = [np.log(sd / mu)]
    for g in ((5, 6), (7,), (8,)):
        q = np.log1p(np.clip(view[:, :, list(g)], 0, None))
        info += [q.mean((1, 2)), np.log(q.std((1, 2)) + 1e-3)]
    info = np.stack(info, 1)

    # Stored rows: prices in basis points from the first midpoint; sizes clipped.
    # Quote sizes (5, 6) are last-value channels with heavy tails: store log1p(size), which
    # the warp picks without summing and which avoids float16 saturation. Volume and count
    # (7, 8) are summed by the warp, so they stay linear and are clipped at VOLUME_CLIP.
    stored = f.copy()
    # Clipped so that a stub quote cannot become inf in float16 and turn every ridge fit into NaN.
    stored[..., list(PRICE_CHANNELS)] = np.clip(
        (f[..., list(PRICE_CHANNELS)] / ref[:, None, None] - 1) * 1e4, -PRICE_CLIP_BPS, PRICE_CLIP_BPS)
    clipped = int((stored[..., 7:] > VOLUME_CLIP).sum())
    stored[..., 5:7] = np.log1p(np.clip(stored[..., 5:7], 0, None))
    stored[..., 7:] = np.clip(stored[..., 7:], 0, VOLUME_CLIP)

    tgt = np.stack([ret / relsd, ret, l5, l5 / relsd, spr, np.log(rv + 1e-6), volsum,
                    np.full(m, np.nan)], 1)
    return stored.astype(np.float16), info, tgt, relsd, clipped


def process_day(a, sel_pos, log_stats):
    """Compute stored arrays for one day. Returns (X, INFO, TGT, VALID) with ticker-major rows."""
    n = len(sel_pos)
    W = WINDOWS_PER_DAY
    X = np.zeros((n, W, ROWS_2S, N_CHANNELS), dtype=np.float16)
    INFO = np.zeros((n, W, N_INFO), dtype=np.float32)
    TGT = np.full((n, W, N_TGT), np.nan, dtype=np.float32)
    VALID = np.zeros((n, W), dtype=bool)
    for w in range(W):
        s_all = a[sel_pos, :, w * SEC_PER_WINDOW:(w + 1) * SEC_PER_WINDOW].astype(np.float64)
        ok = (np.isfinite(s_all[:, 0]).all(1) & np.isfinite(s_all[:, 4]).all(1)
              & (s_all[:, 0] > 0).all(1) & (s_all[:, 4] > 0).all(1))
        idx = np.nonzero(ok)[0]
        VALID[idx, w] = True
        if len(idx) == 0:
            continue
        stored, info, tgt, _, clipped = window_block(s_all[idx])
        X[idx, w] = stored
        INFO[idx, w, :7] = info
        INFO[idx, w, 7] = w / W
        TGT[idx, w] = tgt
        log_stats["clipped"] += clipped
        log_stats["windows"] += len(idx)
    # Next-window return: return of window w+1 if both windows are valid.
    nxt = np.full((n, W), np.nan, dtype=np.float32)
    ok2 = VALID[:, :-1] & VALID[:, 1:]
    nxt[:, :-1] = np.where(ok2, TGT[:, 1:, 1], np.nan)
    TGT[:, :, 7] = nxt
    TGT[~VALID] = np.nan
    return X, INFO, TGT, VALID


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--days", nargs="*", default=None)
    p.add_argument("--cap", type=int, default=N_TICKERS_PER_DAY)
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    days = sorted(d for d in os.listdir(a.raw) if os.path.isdir(os.path.join(a.raw, d)))
    if a.days:
        days = [d for d in days if d in set(a.days)]
    plan = {}
    for d in days:
        sp = split_of(d)
        if sp is None:
            continue
        tickers = read_meta(os.path.join(a.raw, d))
        sel = select_tickers(d, tickers, a.cap)
        plan.setdefault(sp, []).append((d, tickers, sel))

    index = {"config": {"n_tickers_per_day": a.cap, "rows_2s": ROWS_2S, "n_channels": N_CHANNELS,
                        "windows_per_day": WINDOWS_PER_DAY}, "splits": {}}
    mm = {}
    for sp, items in plan.items():
        offsets, rows = {}, 0
        for d, _, sel in items:
            offsets[d] = rows
            rows += len(sel) * WINDOWS_PER_DAY
        index["splits"][sp] = {"days": [d for d, _, _ in items], "rows": rows, "offsets": offsets,
                               "tickers": {d: sel for d, _, sel in items}}
        if rows == 0:
            continue
        mm[sp] = {
            "x": np.lib.format.open_memmap(os.path.join(a.out, f"{sp}_x.npy"), "w+", np.float16, (rows, ROWS_2S, N_CHANNELS)),
            "info": np.lib.format.open_memmap(os.path.join(a.out, f"{sp}_info.npy"), "w+", np.float32, (rows, N_INFO)),
            "tgt": np.lib.format.open_memmap(os.path.join(a.out, f"{sp}_tgt.npy"), "w+", np.float32, (rows, N_TGT)),
            "valid": np.lib.format.open_memmap(os.path.join(a.out, f"{sp}_valid.npy"), "w+", np.bool_, (rows,)),
            "rowday": np.lib.format.open_memmap(os.path.join(a.out, f"{sp}_rowday.npy"), "w+", np.int32, (rows,)),
            "rowwin": np.lib.format.open_memmap(os.path.join(a.out, f"{sp}_rowwin.npy"), "w+", np.int8, (rows,)),
        }

    with open(os.path.join(a.out, "index.json"), "w") as f:
        json.dump(index, f, indent=1)

    stats = {}
    for sp, items in plan.items():
        if sp not in mm:
            continue
        st = {"clipped": 0, "windows": 0}
        for di, (d, tickers, sel) in enumerate(items):
            t0 = time.time()
            a_all = read_features(os.path.join(a.raw, d), len(tickers))
            pos = np.array([tickers.index(t) for t in sel], dtype=np.int64)
            tk = set(tickers)
            assert all(t in tk for t in sel)
            X, INFO, TGT, VALID = process_day(a_all, pos, st)
            del a_all
            off = index["splits"][sp]["offsets"][d]
            n = len(sel)
            sl = slice(off, off + n * WINDOWS_PER_DAY)
            mm[sp]["x"][sl] = X.reshape(n * WINDOWS_PER_DAY, ROWS_2S, N_CHANNELS)
            mm[sp]["info"][sl] = INFO.reshape(-1, N_INFO)
            mm[sp]["tgt"][sl] = TGT.reshape(-1, N_TGT)
            mm[sp]["valid"][sl] = VALID.reshape(-1)
            mm[sp]["rowday"][sl] = di
            mm[sp]["rowwin"][sl] = np.tile(np.arange(WINDOWS_PER_DAY, dtype=np.int8), n)
            print(f"{sp} {d} tickers={n} valid={VALID.mean():.3f} sec={time.time() - t0:.1f}", flush=True)
        for arr in mm[sp].values():
            arr.flush()
        stats[sp] = st
        print(f"{sp}: rows={index['splits'][sp]['rows']} clipped_size_values={st['clipped']}", flush=True)
    with open(os.path.join(a.out, "preprocess_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)


if __name__ == "__main__":
    main()
