"""All learned baselines for one seed: heads, ensembles, conformalised -pi / -U variants, flattened B6, weighted B7.
usage: python experiments/run_baselines.py SEED"""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, torch
torch.set_num_threads(1)
from isr import config as C, data, training as Tr, baselines as B, priors
from isr.conformal import weighted_conformal_quantile, conformal_quantile

NS = 4  # (context-design trial, query-design trial) pairs per training episode
SPL = ["des", "cal", "calpi", "te_P0", "te_P1", "te_P3"]


def pair_data(model, tr):
    X, y, ep, dbar = [], [], [], None
    N = tr.n
    for c in (4, 5):
        d = B.ctx_descriptor(model, tr.id_traj[:, c])
        for q in (2, 3):
            X.append(B.feats(d, tr.id_z[:, q])); y.append(tr.id_y[:, q].numpy()); ep.append(np.arange(N))
    return np.concatenate(X), np.concatenate(y), np.concatenate(ep)


def split_X(model, bk):
    d = B.ctx_descriptor(model, bk.ctx_traj)
    return B.feats(d, bk.qry_z), d.numpy()


def main(seed):
    t0 = time.time()
    tr = Tr.Bank(seed, "tr")
    bks = {s: Tr.Bank(seed, s) for s in SPL}
    meta = {s: data.load(s, ["ctx_flag", "theta", "qry_y"]) for s in SPL}
    for s in SPL:
        meta[s] = dict(flag=meta[s]["ctx_flag"].astype(int), theta=meta[s]["theta"], y=meta[s]["qry_y"].astype(np.float64))
    y = {s: meta[s]["y"] for s in SPL}
    flag = {s: meta[s]["flag"] for s in SPL}
    out = {}
    timing = {}

    def put(method, variant, prior, lo, hi):
        out[f"{method}|{variant}|{prior}|lo"] = np.asarray(lo, np.float64)
        out[f"{method}|{variant}|{prior}|hi"] = np.asarray(hi, np.float64)

    def conf_all(method, raw, groups_fn=None, kind="cqr"):
        """raw[split] = (lo, hi). Produces -pi (calpi) and -U (cal) conformalised variants for every test prior."""
        for var, cs in (("pi", "calpi"), ("U", "cal")):
            g = (lambda s: np.zeros(len(y[s]), int)) if groups_fn is None else groups_fn
            qh = B.cqr_fit(raw[cs][0], raw[cs][1], y[cs], g(cs))
            for p, ts in C.TEST_PRIORS.items():
                lo, hi = B.cqr_apply(raw[ts][0], raw[ts][1], g(ts), qh)
                put(method, var, p, lo, hi)

    # ---------------------------------------------------------------- B1 (+ B4, B5, B6, B7 on its descriptor)
    cfg1, _ = Tr.best_cfg("b1", seed)
    b1, ck1 = B.load_ctx(seed, "b1", cfg1)
    Xtr, ytr, eptr = pair_data(b1, tr)
    Xs, ds = {}, {}
    for s in SPL:
        Xs[s], ds[s] = split_X(b1, bks[s])
    yhat1 = {s: B.query_readout(b1, torch.as_tensor(ds[s]), bks[s].qry_z) for s in SPL}
    for p, ts in C.TEST_PRIORS.items():
        put("B1", "point", p, yhat1[ts], yhat1[ts])
    # B4 a/b/d
    d_tr_ctx = B.ctx_descriptor(b1, tr.ctx_traj if hasattr(tr, "ctx_traj") else tr.id_traj[:, 4]).numpy()
    grp_d = B.kmeans_groups(d_tr_ctx)
    for name, gfn in (("B4a", lambda s: np.zeros(len(y[s]), int)), ("B4b", lambda s: flag[s]), ("B4d", lambda s: grp_d(ds[s]))):
        for var, cs in (("pi", "calpi"), ("U", "cal")):
            q = B.residual_fit(np.abs(y[cs] - yhat1[cs]), gfn(cs))
            for p, ts in C.TEST_PRIORS.items():
                c = np.array([q.get(int(g), np.inf) for g in gfn(ts)])
                put(name, var, p, yhat1[ts] - c, yhat1[ts] + c)
    # B5 (CQR heads) b / d
    h5 = B.fit_head(Xtr, ytr, Xs["des"], y["des"], "quant", B.PRED_Q, seed=seed)
    raw5 = {s: tuple(np.sort(h5(Xs[s]), 1).T) for s in SPL}
    for p, ts in C.TEST_PRIORS.items():
        put("B5raw", "raw", p, *raw5[ts])
    for name, gfn in (("B5b", lambda s: flag[s]), ("B5d", lambda s: grp_d(ds[s]))):
        for var, cs in (("pi", "calpi"), ("U", "cal")):
            qh = B.cqr_fit(raw5[cs][0], raw5[cs][1], y[cs], gfn(cs))
            for p, ts in C.TEST_PRIORS.items():
                lo, hi = B.cqr_apply(raw5[ts][0], raw5[ts][1], gfn(ts), qh)
                put(name, var, p, lo, hi)
    # B7: weighted conformal on B5b with the true density ratio at calibration theta (calpi), Mondrian by flag
    th_cp = meta["calpi"]["theta"]
    for p, ts in C.TEST_PRIORS.items():
        tgt = {"P0": "pi", "P1": "P1", "P3": "U"}[p]
        w = priors.density(tgt, th_cp[:, 0], th_cp[:, 1]) / priors.density("pi", th_cp[:, 0], th_cp[:, 1])
        E = np.maximum(raw5["calpi"][0] - y["calpi"], y["calpi"] - raw5["calpi"][1])
        corr = np.zeros(len(flag[ts]))
        for f in (0, 1):
            m = flag["calpi"] == f
            q = weighted_conformal_quantile(E[m], w[m], w[m].max(), C.ALPHA)
            corr[flag[ts] == f] = q
        put("B7", "oracle", p, raw5[ts][0] - corr, raw5[ts][1] + corr)
    # B6: range regression with flattened weights (label-free U, oracle O), Mondrian-by-flag CQR on D_cal (uniform)
    dbar = np.mean([B.ctx_descriptor(b1, tr.id_traj[:, k]).numpy() for k in range(6)], 0)
    wU = B.knn_flatten_weights(dbar)[eptr]
    th_tr = tr.theta.numpy()
    wO = (priors.density("U", th_tr[:, 0], th_tr[:, 1]) / priors.density("pi", th_tr[:, 0], th_tr[:, 1]))[eptr]
    for name, w in (("B6U", wU), ("B6O", wO)):
        h6 = B.fit_head(Xtr, ytr, Xs["des"], y["des"], "quant", B.RANGE_Q, w=w, seed=seed)
        raw6 = {s: tuple(np.sort(h6(Xs[s]), 1).T) for s in SPL}
        qh = B.cqr_fit(raw6["cal"][0], raw6["cal"][1], y["cal"], flag["cal"])
        for p, ts in C.TEST_PRIORS.items():
            put(name + "raw", "raw", p, *raw6[ts])
            lo, hi = B.cqr_apply(raw6[ts][0], raw6[ts][1], flag[ts], qh)
            put(name, "U", p, lo, hi)
    timing["b1_family_s"] = time.time() - t0

    # ---------------------------------------------------------------- B2: 5-member ensemble with heteroscedastic heads
    mus = {s: [] for s in SPL}; sds = {s: [] for s in SPL}
    for m in range(5):
        if m == 0:
            mod = b1
        else:
            mod, _ = B.load_ctx(seed, "b1", cfg1, member=m)
        Xt, yt, _ = pair_data(mod, tr)
        Xm = {s: split_X(mod, bks[s])[0] for s in SPL}
        hg = B.fit_head(Xt, yt, Xm["des"], y["des"], "gauss", seed=seed * 7 + m)
        for s in SPL:
            mu, sd = hg(Xm[s]); mus[s].append(mu); sds[s].append(sd)
    raw2 = {s: (B.mixture_quantile(np.array(mus[s]), np.array(sds[s]), 0.05), B.mixture_quantile(np.array(mus[s]), np.array(sds[s]), 0.95)) for s in SPL}
    for p, ts in C.TEST_PRIORS.items():
        put("B2", "raw", p, *raw2[ts])
    conf_all("B2", raw2)

    # ---------------------------------------------------------------- B3: MC dropout + heteroscedastic head
    cfg3, _ = Tr.best_cfg("b3", seed)
    b3, _ = B.load_ctx(seed, "b3", cfg3)
    torch.manual_seed(seed + 31)
    raw3 = {}
    for s in SPL:
        samples = []
        b3.train()                      # dropout active (MC dropout)
        for _ in range(30):
            d = B.ctx_descriptor(b3, bks[s].ctx_traj)
            samples.append(B.query_readout(b3, d, bks[s].qry_z))
        b3.eval()
        sm = np.array(samples)
        raw3[s] = (np.quantile(sm, 0.05, 0), np.quantile(sm, 0.95, 0))
    for p, ts in C.TEST_PRIORS.items():
        put("B3MCD", "raw", p, *raw3[ts])
    conf_all("B3MCD", raw3)
    Xt3, yt3, _ = pair_data(b3, tr)
    X3 = {s: split_X(b3, bks[s])[0] for s in SPL}
    h3 = B.fit_head(Xt3, yt3, X3["des"], y["des"], "gauss", seed=seed + 3)
    raw3h = {}
    for s in SPL:
        mu, sd = h3(X3[s]); raw3h[s] = (mu - 1.644854 * sd, mu + 1.644854 * sd)
    for p, ts in C.TEST_PRIORS.items():
        put("B3het", "raw", p, *raw3h[ts])
    conf_all("B3het", raw3h)

    # ---------------------------------------------------------------- B9: conditional VAE, 50 samples
    cfg9, _ = Tr.best_cfg("b9", seed)
    b9, _ = B.load_ctx(seed, "b9", cfg9)
    gen = torch.Generator().manual_seed(seed + 91)
    raw9 = {}
    for s in SPL:
        samples = []
        for _ in range(50):
            d, _ = b9.describe(bks[s].ctx_traj.unsqueeze(1), sample=True, gen=gen)
            samples.append(B.query_readout(b9, d.detach(), bks[s].qry_z))
        sm = np.array(samples)
        raw9[s] = (np.quantile(sm, 0.05, 0), np.quantile(sm, 0.95, 0))
    for p, ts in C.TEST_PRIORS.items():
        put("B9", "raw", p, *raw9[ts])
    conf_all("B9", raw9)
    timing["total_s"] = time.time() - t0
    np.savez(os.path.join(C.DATA, f"baselines_seed{seed}.npz"), **out)
    json.dump(dict(seed=seed, cfg_b1=cfg1, cfg_b3=cfg3, cfg_b9=cfg9, **timing), open(os.path.join(C.RUNS, f"baselines_seed{seed}.json"), "w"))
    print("done", timing, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
