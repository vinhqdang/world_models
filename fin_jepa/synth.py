"""Synthetic raw days in the daystore layout, for CPU tests only (no real market data).

Each day: <out>/<YYYY-MM-DD>/features.npy.zst (float32, (tickers, 9, 23400)) and meta.json.
Some windows have missing or non-positive quotes, and some seconds have zero volume, so
the validity and zero-volume paths are exercised.

Usage: python -I -B synth.py --out DIR [--days ...] [--tickers 12] [--seed 0]
"""
import argparse
import io
import json
import os

import numpy as np
import zstandard

DEFAULT_DAYS = [
    "2019-07-01", "2019-08-01", "2019-09-02", "2019-10-01",   # enc
    "2019-11-01", "2019-11-04",                                 # b1fit
    "2019-12-02", "2020-01-02",                                 # b1test
    "2020-08-03", "2020-08-04",                                 # b2fit
    "2020-09-01", "2020-09-02",                                 # b2test
]


def make_day(rng, n_tick, day):
    rows = 23400
    arr = np.zeros((n_tick, 9, rows), dtype=np.float32)
    mid = rng.uniform(20, 100, size=n_tick)
    for t in range(n_tick):
        steps = rng.normal(0, 0.0004, size=rows)
        logp = np.log(mid[t]) + np.cumsum(steps)
        m = np.exp(logp)
        half = m * rng.uniform(0.0005, 0.002, size=rows) / 2
        bid = m - half
        ask = m + half
        arr[t, 0] = bid
        arr[t, 4] = ask
        arr[t, 1] = m + rng.normal(0, 0.0002, size=rows)
        arr[t, 2] = m * (1 + np.abs(rng.normal(0, 0.0003, size=rows)))
        arr[t, 3] = m * (1 - np.abs(rng.normal(0, 0.0003, size=rows)))
        arr[t, 5] = rng.integers(100, 5000, size=rows)
        arr[t, 6] = rng.integers(100, 5000, size=rows)
        vol = rng.integers(0, 2000, size=rows).astype(np.float32)
        vol[rng.random(rows) < 0.05] = 0.0
        arr[t, 7] = vol
        arr[t, 8] = rng.integers(0, 20, size=rows)
        # a few windows with a missing quote for one ticker
        if rng.random() < 0.3:
            w = int(rng.integers(0, 26))
            arr[t, 0, w * 900 + 100:w * 900 + 110] = np.nan
    return arr


def write_day(out, day, arr, tickers):
    ddir = os.path.join(out, day)
    os.makedirs(ddir, exist_ok=True)
    bio = io.BytesIO()
    np.save(bio, arr, allow_pickle=False)
    with open(os.path.join(ddir, "features.npy.zst"), "wb") as f:
        f.write(zstandard.ZstdCompressor(level=3).compress(bio.getvalue()))
    meta = {"version": 1, "date": day, "tickers": tickers, "rows": 23400, "open_tod": 0,
            "columns": 9, "layout": "ticker,channel,row", "dtype": "float32", "synthetic": True}
    with open(os.path.join(ddir, "meta.json"), "w") as f:
        json.dump(meta, f)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--days", nargs="*", default=DEFAULT_DAYS)
    p.add_argument("--tickers", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    for day in a.days:
        tickers = sorted(f"S{t:03d}" for t in range(a.tickers))
        write_day(a.out, day, make_day(rng, a.tickers, day), tickers)
    print(f"wrote {len(a.days)} synthetic days to {a.out}")


if __name__ == "__main__":
    main()
