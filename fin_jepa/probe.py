"""Linear probes on frozen encoders: ridge on within-(day, window) ranks, rank IC per day.

Encoder mode: embeddings of unwarped views from a checkpoint (final.pt, milestone_*.pt
or init_s*.pt). Raw mode (--raw-reference): ridge on the flattened unwarped view plus the
info token, the ceiling reference from PLAN.md section 4.

Per block (1: fit b1fit, test b1test; 2: fit b2fit, test b2test) the ridge is fitted on
standardised features of the fit split with alpha 10 (fixed). Output: per test day, the
mean over windows of the cross-sectional rank IC, for each target, on the 192-d output
(mean-pooled encoder) and on the 64-d projection z. The persistent S targets (log spread,
log realised vol) are also probed as residuals on the info token (fit month only), and the
info-token-only IC of the raw S targets is reported under "ic_info_only". Also RankMe on 10k fit windows and,
for joint arms, the predictor gate (held-out MSE vs copy-last and vs mean).

Usage:
  python -I -B probe.py --data DATA --ckpt RUNS/B_s0/final.pt --arm B --seed 0 --ckpt-name final --out RESULTS
  python -I -B probe.py --data DATA --raw-reference --out RESULTS
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import PROBE_SPLITS, SEQ_LEN, WINDOWS_PER_DAY, VIEW_LEN, N_INFO, N_CHANNELS  # noqa: E402
from data import SplitStore, seq_starts, unwarped_views  # noqa: E402
from model import Encoder, Predictor, RMSNormMLP  # noqa: E402

TARGETS = ["P", "ret", "last5", "last5_rel", "log_spread", "log_rv", "log_vol", "next_ret"]
# (name, column in tgt, raw S name): S residualised on the info token, fitted per block on the fit month
RESID_SPECS = [("log_spread_res", 4, "log_spread"), ("log_rv_res", 5, "log_rv")]
RESID_NAMES = [r[0] for r in RESID_SPECS]
ALPHA = 10.0
MIN_N = 20


def group_rank(values, gid):
    """Rank within groups, scaled to (0, 1) minus 0.5. NaN where values is not finite."""
    out = np.full(len(values), np.nan)
    idx = np.nonzero(np.isfinite(values))[0]
    if len(idx) == 0:
        return out
    order = np.lexsort((values[idx], gid[idx]))
    si = idx[order]
    g = gid[si]
    starts = np.concatenate([[0], np.nonzero(np.diff(g))[0] + 1])
    counts = np.diff(np.concatenate([starts, [len(g)]]))
    pos = np.arange(len(g)) - np.repeat(starts, counts)
    out[si] = (pos + 1) / (np.repeat(counts, counts) + 1) - 0.5
    return out


def ic_by_day(pred, tgt, gid, day_of_gid):
    """Mean over windows of the rank correlation across tickers, averaged within each day."""
    m = np.isfinite(pred) & np.isfinite(tgt)
    rp = group_rank(pred[m], gid[m])
    rt = group_rank(tgt[m], gid[m])
    g = gid[m]
    _, inv = np.unique(g, return_inverse=True)
    G = inv.max() + 1
    n = np.bincount(inv, minlength=G).astype(np.float64)
    sx = np.bincount(inv, rp, G)
    sy = np.bincount(inv, rt, G)
    sxx = np.bincount(inv, rp * rp, G)
    syy = np.bincount(inv, rt * rt, G)
    sxy = np.bincount(inv, rp * rt, G)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (sxy - sx * sy / n) / np.sqrt((sxx - sx ** 2 / n) * (syy - sy ** 2 / n))
    gu = np.zeros(G, dtype=np.int64)
    gu[inv] = g
    keep = (n > MIN_N) & np.isfinite(r)
    days = day_of_gid(gu[keep])
    out = {}
    for d in np.unique(days):
        out[int(d)] = float(r[keep][days == d].mean())
    return out


def ridge(X, y, alpha=ALPHA, chunk=50000):
    """Ridge on standardised X (float32 ok) with float64 normal equations, accumulated in chunks."""
    n, d = X.shape
    mu = np.zeros(d)
    sq = np.zeros(d)
    for i in range(0, n, chunk):
        c = X[i:i + chunk].astype(np.float64)
        mu += c.sum(0)
        sq += (c * c).sum(0)
    mu /= n
    sd = np.sqrt(np.maximum(sq / n - mu * mu, 0)) + 1e-8
    ym = y.mean()
    A = alpha * np.eye(d)
    b = np.zeros(d)
    for i in range(0, n, chunk):
        c = (X[i:i + chunk].astype(np.float64) - mu) / sd
        A += c.T @ c
        b += c.T @ (y[i:i + chunk] - ym)
    w = np.linalg.solve(A, b)

    def predict(Z):
        out = np.empty(len(Z))
        for i in range(0, len(Z), chunk):
            out[i:i + chunk] = ((Z[i:i + chunk].astype(np.float64) - mu) / sd) @ w + ym
        return out
    return predict


def embed(store, enc, proj, rows, device, bs=4096, raw=False):
    """Features for the given rows: encoder 192-d and 64-d z, or raw flattened views."""
    H, Z, RAW = [], [], []
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            r = rows[i:i + bs]
            x = store.rows_x(r)
            views, info = unwarped_views(x, store.info[r], device)
            if raw:
                RAW.append(torch.cat([views.flatten(1), info], 1).cpu().numpy())
                continue
            h = enc(views, info)
            H.append(h.cpu().numpy())
            Z.append(proj(h).cpu().numpy())
    if raw:
        return np.concatenate(RAW), None  # float32 to bound memory
    return np.concatenate(H), np.concatenate(Z)


def rankme(H, rng, n=10000):
    idx = rng.choice(len(H), size=min(n, len(H)), replace=False)
    s = np.linalg.svd(H[idx].astype(np.float64), compute_uv=False)
    p = s / s.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def load_encoder(path, device, width, layers):
    st = torch.load(path, map_location=device, weights_only=False)
    enc = Encoder(width, layers).to(device)
    proj = RMSNormMLP(width, 4 * width, 64).to(device)
    enc.load_state_dict(st["enc"])
    proj.load_state_dict(st["proj"])
    enc.eval()
    proj.eval()
    pred = None
    if st.get("pred") is not None:
        pred = Predictor(64, width).to(device)
        pred.load_state_dict(st["pred"])
        pred.eval()
    return enc, proj, pred


def predictor_gate(store, enc, proj, pred, device, rng, n_seq=4000):
    starts = store.valid_starts
    if len(starts) == 0:
        return None
    pick = starts[rng.integers(0, len(starts), size=min(n_seq, len(starts)))]
    rows = (pick[:, None] + np.arange(SEQ_LEN)[None, :]).reshape(-1)
    _, Z = embed(store, enc, proj, rows, device)
    Z = Z.reshape(len(pick), SEQ_LEN, -1)
    with torch.no_grad():
        P = pred(torch.as_tensor(Z, dtype=torch.float32, device=device)).cpu().numpy().astype(np.float64)
    mse_pred = float(((P[:, :-1] - Z[:, 1:]) ** 2).mean())
    mse_copy = float(((Z[:, :-1] - Z[:, 1:]) ** 2).mean())
    mu = Z.reshape(-1, Z.shape[-1]).mean(0)
    mse_mean = float(((mu - Z[:, 1:]) ** 2).mean())
    return {"mse_pred": mse_pred, "mse_copy_last": mse_copy, "mse_predict_mean": mse_mean,
            "n_sequences": int(len(pick))}


def run_block(stores, block, device, rng, mode, enc=None, proj=None):
    fit_name, test_name = (("b1fit", "b1test") if block == 1 else ("b2fit", "b2test"))
    out = {}
    feats = {}
    for name in (fit_name, test_name):
        s = stores[name]
        rows = np.nonzero(s.valid)[0]
        F, Z = embed(s, enc, proj, rows, device, raw=(mode == "raw"))
        feats[name] = (rows, F, Z)
    rows_f, Ff, Zf = feats[fit_name]
    rows_t, Ft, Zt = feats[test_name]
    sf, st = stores[fit_name], stores[test_name]
    gid_f = (sf.rowday[rows_f].astype(np.int64) * WINDOWS_PER_DAY + sf.rowwin[rows_f].astype(np.int64))
    gid_t = (st.rowday[rows_t].astype(np.int64) * WINDOWS_PER_DAY + st.rowwin[rows_t].astype(np.int64))
    days_t = list(st.days)
    day_of = lambda g: g // WINDOWS_PER_DAY  # noqa: E731
    day_idx = sorted(set(int(d) for d in np.unique(day_of(gid_t))))
    out["days"] = [days_t[i] for i in day_idx]
    out["ic"] = {}
    # Persistent S targets are residualised on the info token (Amendment 1). The info-token-only
    # prediction is reported on its own, then the encoder is probed on the residual.
    info_f = sf.info[rows_f].astype(np.float64)
    info_t = st.info[rows_t].astype(np.float64)
    out["ic_info_only"] = {}
    specs = []  # (name, fit target (ranks, fit split), test target values for the IC)
    for j, tname in enumerate(TARGETS):
        specs.append((tname, group_rank(sf.tgt[rows_f, j].astype(np.float64), gid_f),
                      st.tgt[rows_t, j].astype(np.float64)))
    for rname, j, raw_name in RESID_SPECS:
        rank_f = group_rank(sf.tgt[rows_f, j].astype(np.float64), gid_f)
        ok_f = np.isfinite(rank_f)
        info_model = ridge(info_f[ok_f], rank_f[ok_f])
        rank_t = group_rank(st.tgt[rows_t, j].astype(np.float64), gid_t)
        res_f = rank_f - info_model(info_f)
        res_t = rank_t - info_model(info_t)
        specs.append((rname, group_rank(res_f, gid_f), res_t))
        d_info = ic_by_day(info_model(info_t), st.tgt[rows_t, j].astype(np.float64), gid_t, day_of)
        out["ic_info_only"][raw_name] = {days_t[k]: d_info.get(k, float("nan")) for k in day_idx}
    for label, Ftr_all, Fte_all in (("h", Ff, Ft), ("z", Zf, Zt)) if mode != "raw" else (("raw", Ff, Ft),):
        out["ic"][label] = {}
        for tname, yfit, ytest in specs:
            fit_ok = np.isfinite(yfit)
            model = ridge(Ftr_all[fit_ok], yfit[fit_ok])
            pred = model(Fte_all)  # float64 predictions per chunk
            d = ic_by_day(pred, ytest, gid_t, day_of)
            out["ic"][label][tname] = {days_t[k]: d.get(k, float("nan")) for k in day_idx}
    if mode != "raw":
        out["rankme_h"] = rankme(Ff, rng)
        out["rankme_z"] = rankme(Zf, rng)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ckpt")
    p.add_argument("--arm", default="R")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt-name", default="final")
    p.add_argument("--width", type=int, default=192)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--raw-reference", action="store_true")
    p.add_argument("--device", default="auto")
    a = p.parse_args(argv)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    with open(os.path.join(a.data, "index.json")) as f:
        index = json.load(f)
    stores = {}
    for name in PROBE_SPLITS:
        if name in index["splits"]:
            stores[name] = SplitStore(a.data, name, device="cpu")
            stores[name].days = index["splits"][name]["days"]
    rng = np.random.default_rng(12345)
    result = {"tag": "raw_reference" if a.raw_reference else f"{a.arm}_s{a.seed}_{a.ckpt_name}"}
    if a.raw_reference:
        result["blocks"] = {f"b{b}": run_block(stores, b, device, rng, "raw") for b in (1, 2)}
        name = "probe_raw_reference.json"
    else:
        enc, proj, pred = load_encoder(a.ckpt, device, a.width, a.layers)
        result["arm"], result["seed"], result["ckpt"] = a.arm, a.seed, a.ckpt_name
        result["blocks"] = {}
        for b in (1, 2):
            fit_name = "b1fit" if b == 1 else "b2fit"
            result["blocks"][f"b{b}"] = run_block(stores, b, device, rng, "enc", enc, proj)
        if pred is not None:
            result["pred_gate"] = predictor_gate(stores["b1fit"], enc, proj, pred, device, rng)
        name = f"probe_{result['tag']}.json"
    with open(os.path.join(a.out, name), "w") as f:
        json.dump(result, f)
    print(f"wrote {os.path.join(a.out, name)} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
