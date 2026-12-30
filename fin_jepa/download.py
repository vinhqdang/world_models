"""Download features.npy.zst and meta.json of the daystore days used by the experiment.

Anonymous by default (HF_TOKEN is used if set). HTTP 429 and 5xx responses wait for the
Retry-After header (300 s if absent) and retry; network errors back off. Files are
written to a .part name and renamed only when their size matches the Hub listing.
Each day goes into its own directory, <out>/<YYYY-MM-DD>/, containing only the two files.

Usage:
  python -I -B download.py --out /path/to/raw [--months 2019-07 2020-09] [--only-days 2019-11-01]
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import HF_PREFIX, HF_REPO, SPLIT_MONTHS  # noqa: E402

FILES = ("features.npy.zst", "meta.json")
DAY_RE = re.compile(rf"^{HF_PREFIX}/(\d{{4}})/(\d{{2}})/(\d{{4}}-\d{{2}}-\d{{2}})/(features\.npy\.zst|meta\.json)$")


def _headers():
    h = {"User-Agent": "daystore-fetch/1.0"}
    if os.environ.get("HF_TOKEN"):
        h["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    return h


def open_url(url, max_tries=12, default_wait=300, timeout=120, log=print):
    """Open a URL, waiting out 429 and 5xx responses."""
    for attempt in range(1, max_tries + 1):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=_headers()), timeout=timeout)
        except urllib.error.HTTPError as e:
            if e.code not in (429,) and e.code < 500:
                raise
            if attempt == max_tries:
                raise
            wait = int(e.headers.get("Retry-After") or 0) or default_wait
            log(f"HTTP {e.code} (attempt {attempt}); waiting {wait} s before retrying")
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == max_tries:
                raise
            wait = min(60 * attempt, 600)
            log(f"network error {e!r} (attempt {attempt}); waiting {wait} s")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def list_files(base, log=print):
    """All files of the dataset from the Hub tree API, following Link: rel=next."""
    url = f"{base}/api/datasets/{HF_REPO}/tree/main?recursive=true&limit=1000"
    entries = []
    while url:
        with open_url(url, log=log) as r:
            entries += json.loads(r.read().decode("utf-8"))
            link = r.headers.get("Link") or ""
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return [e for e in entries if e.get("type") == "file"]


def select_days(files, months=None, only_days=None):
    """Map day -> {filename: (path, size)} for the requested months and days."""
    wanted_months = set(months) if months else {m for ms in SPLIT_MONTHS.values() for m in ms}
    days = {}
    for f in files:
        m = DAY_RE.match(f["path"])
        if not m:
            continue
        year, month, day, name = m.group(1), m.group(2), m.group(3), m.group(4)
        if f"{year}-{month}" not in wanted_months:
            continue
        if only_days and day not in only_days:
            continue
        days.setdefault(day, {})[name] = (f["path"], int(f["size"]))
    return dict(sorted(days.items()))


def fetch_day(base, day, entries, out_root, log=print):
    ddir = os.path.join(out_root, day)
    os.makedirs(ddir, exist_ok=True)
    for name in FILES:
        path, size = entries[name]
        dest = os.path.join(ddir, name)
        if os.path.exists(dest) and os.path.getsize(dest) == size:
            continue
        url = f"{base}/datasets/{HF_REPO}/resolve/main/{path}"
        tmp = dest + ".part"
        with open_url(url, log=log) as r, open(tmp, "wb") as out:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        if os.path.getsize(tmp) != size:
            os.remove(tmp)
            raise RuntimeError(f"{path}: got a different size from the listing; rerun to retry")
        os.replace(tmp, dest)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="empty or existing raw directory")
    p.add_argument("--base", default="https://huggingface.co")
    p.add_argument("--months", nargs="*", default=None)
    p.add_argument("--only-days", nargs="*", default=None)
    p.add_argument("--pause", type=float, default=0.5, help="seconds between files")
    p.add_argument("--list-only", action="store_true", help="write manifest.json and stop (no file downloads)")
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    files = list_files(a.base)
    days = select_days(files, a.months, a.only_days)
    n_files = sum(len(v) for v in days.values())
    total = sum(s for v in days.values() for _, s in v.values())
    print(f"{len(days)} days, {n_files} files, {total / 1e9:.2f} GB", flush=True)
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump({d: {k: v[0] for k, v in e.items()} for d, e in days.items()}, f, indent=1)
    if a.list_only:
        return
    for i, (day, entries) in enumerate(days.items(), 1):
        fetch_day(a.base, day, entries, a.out)
        print(f"[{i}/{len(days)}] {day} done", flush=True)
        time.sleep(a.pause)


if __name__ == "__main__":
    main()
