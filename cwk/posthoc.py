"""POST-HOC / EXPLORATORY arms (not part of the pre-registered protocol, results/paper/PROTOCOL.md).
Added after the referee report (internal/REVIEW_round1.md B10, I12, I7). No existing arm or file is changed: ``install()``
registers the new arm names in cwk.pipeline at run time (monkey-patch of the dispatch only).

    hh_binned_nug_rR   hh_binned_nug with the lift rank = true R of the cell (as rc_eb_gmm uses), everything else identical
    rc_eb_gmm_r4       rc_eb_gmm with the HH lift rank 4 (as hh_binned_nug) instead of R; Ks, restarts, steps as rc_eb_gmm
    rc_eb_gmm_b4       rc_eb_gmm fitted separately in 4 context bins (HH binning: k-means on the first 8 PCs), lift rank R,
                       Ks=(16,), restarts 2, bin-wise training / validation split of the rc_eb_gmm split
    hh_binned_nug_exm  X4: hh_binned_nug evaluated with the exact (simulator) mean instead of the learned mean (see paper_x4.py)
"""
import time
import numpy as np
import torch
from cwk import pipeline as PL, eb as EB, kernels as KR

NEW_ARMS = {"hh_binned_nug_rR", "rc_eb_gmm_r4", "rc_eb_gmm_b4", "hh_binned_nug_exm"}
_orig = {}


def true_R(ctx):
    return ctx["cfg"].get("eb_rank") or max(int(ctx["cell"].r or 3), 2)     # exactly as PL._eb_inputs


def _eb_inputs_rank(ctx, R, key):
    if key not in ctx["cache"]:
        model, psi = PL._hh(ctx, 1, R)
        G0 = model.Gs[0]
        kd, tr, va = ctx["kd"], ctx["tr"], ctx["va"]
        P_ = torch.as_tensor(psi, dtype=torch.float64)
        r = kd.r.double()
        eb = dict(R=R, G0=G0, Ptr=P_[tr], Pva=P_[va], rtr=r[tr], rva=r[va], Gtr=EB.G_of(psi[tr], G0), Gva=EB.G_of(psi[va], G0),
                  Ps=[ctx["psi_pop"][k].double() for k in range(ctx["K"])], r=ctx["r_std"].double())
        eb["Gs"] = [torch.einsum("bq,qdr->bdr", p, G0) for p in eb["Ps"]]
        ctx["cache"][key] = eb
    return ctx["cache"][key]


def _hh_nug_rank(ctx, arm, bins, rank):
    """Copy of pipeline._hh_nug_arm (basis x, not ref) with a free lift rank."""
    kd = ctx["kd"]
    model, psi = PL._hh(ctx, bins, rank, "x")
    Gtr, rtr, Gva, rva = PL._split_G(ctx, model, psi)
    ll = {c: PL.nug_loglik(Gva, rva, c) for c in PL.NUG_GRID}
    ctx["diag"][f"nug_ll_{arm}"] = {str(c): v for c, v in ll.items()}
    hs = ctx["hs"].numpy()
    Gs = model.G(hs, PL._pop_psi(ctx, 0, "x").numpy())
    Gts = [model.G(hs, PL._pop_psi(ctx, k, "x").numpy()) for k in range(1, ctx["K"])]
    r = ctx["r_std"].double()
    c_use = max(ll, key=ll.get)
    ctx["diag"][f"nug_c_{arm}"] = c_use
    ctx["diag"][f"nll_{arm}"] = -ll[c_use]
    ctx["diag"][f"rank_{arm}"] = rank
    ctx["record"](arm, ctx["from_delta"]([t.float() for t in PL.nug_transport(Gs, Gts, r, c_use)]))


def _eb_b4(ctx, arm, bins=4):
    cfg, K = ctx["cfg"], ctx["K"]
    R = true_R(ctx)
    kd, tr, va = ctx["kd"], ctx["tr"], ctx["va"]
    model, psi = PL._hh(ctx, bins, R, "x")        # binned HH lift (rank R), fitted on the training transitions as in rc_eb_gmm
    h = kd.h.numpy()
    r = kd.r.double()
    ltr, lva = model.labels(h[tr]), model.labels(h[va])
    hs = ctx["hs"].numpy()
    lpop = model.labels(hs)
    Gs = [model.G(hs, ctx["psi_pop"][k].numpy()) for k in range(K)]
    rp = ctx["r_std"].double()
    xi = torch.zeros(len(rp), R, dtype=torch.float64)
    nlls, ns, fallback = [], [], []
    t0 = time.time()
    Gtr_all, Gva_all = model.G(h[tr], psi[tr]), model.G(h[va], psi[va])
    for b in range(bins):
        mt, mv, mp = ltr == b, lva == b, lpop == b
        if mp.sum() == 0:
            continue
        if mt.sum() < 500 or mv.sum() < 50:      # too little data in the bin: pooled fit on all bins' G (documented fallback)
            fallback.append(b)
            mt, mv = np.ones_like(mt), np.ones_like(mv)
            Gt_, rt_, Gv_, rv_ = Gtr_all, r[tr], Gva_all, r[va]
        else:
            Gt_, rt_, Gv_, rv_ = Gtr_all[mt], r[tr][mt], Gva_all[mv], r[va][mv]
        mdl, v, info = EB.fit_rc_eb_gmm(Gt_, rt_, Gv_, rv_, Ks=(16,), restarts=cfg.get("eb_restarts", 2),
                                        steps=cfg.get("eb_steps", 3000), seed=ctx["seed"])
        nlls.append(v), ns.append(int(mt.sum()))
        xi[torch.as_tensor(mp)] = EB.posterior_xi(mdl, Gs[0][torch.as_tensor(mp)], rp[torch.as_tensor(mp)])
    w = np.asarray(ns, float)
    ctx["diag"]["nll_rc_eb_gmm_b4"] = float((np.asarray(nlls) * w).sum() / w.sum())
    ctx["diag"]["b4_fallback_bins"] = fallback
    ctx["log"](f"  rc_eb_gmm_b4 fit {time.time() - t0:.0f}s bins used {len(ns)} fallback {fallback}")
    ctx["record"](arm, ctx["from_delta"](PL._xi_delta(ctx, Gs[1:], xi)))


def _hh_nug_exact_mean(ctx, arm):
    """X4. The SAME linear rule as hh_binned_nug (same binned HH kernel G, rank 4, same nugget c chosen on the learned-mean factual
    validation residuals) but evaluated about the EXACT conditional mean instead of the learned mean: residual of the executed outcome
    about m(a_0) and prediction m(a_k) + sigma L_k r. PRIVILEGED (uses the simulator's counterfactual draws). m is the parent's
    mean over the draws of the opposite parity fold (as oracle_kernel*; a draw never enters its own mean)."""
    cell, kd = ctx["cell"], ctx["kd"]
    coords, sigma = cell.coords, ctx["sigma"]
    truth, E, K, d = ctx["truth"], ctx["E"], ctx["K"], ctx["d"]
    N = truth.shape[0]
    y = np.asarray(truth, np.float64)[..., coords]                 # (N, E, K, d)
    fold = np.arange(E) % 2
    m = np.empty_like(y)
    for f in (0, 1):
        m[:, fold == f] = y[:, fold != f].mean(1)[:, None]
    model, psi = PL._hh(ctx, ctx["cfg"].get("bins", 8), 4, "x")
    Gtr, rtr, Gva, rva = PL._split_G(ctx, model, psi)
    ll = {c: PL.nug_loglik(Gva, rva, c) for c in PL.NUG_GRID}
    c_use = max(ll, key=ll.get)
    ctx["diag"]["nug_c_" + arm] = c_use
    hs = ctx["hs"].numpy()
    Gs = model.G(hs, PL._pop_psi(ctx, 0, "x").numpy())
    Gts = [model.G(hs, PL._pop_psi(ctx, k, "x").numpy()) for k in range(1, K)]
    r = torch.as_tensor(((y[:, :, 0] - m[:, :, 0]) / sigma).reshape(N * E, d), dtype=torch.float64)
    dl = PL.nug_transport(Gs, Gts, r, c_use)
    pred = ctx["base"].copy()
    for k in range(1, K):
        pred[:, :, k, coords] = m[:, :, k] + sigma * dl[k - 1].numpy().reshape(N, E, d)
    ctx["record"](arm, pred)


def run_arm(ctx, arm):
    cfg, R = ctx["cfg"], true_R(ctx)
    if arm == "hh_binned_nug_rR":
        _hh_nug_rank(ctx, arm, cfg.get("bins", 8), R)
    elif arm == "rc_eb_gmm_r4":
        eb = _eb_inputs_rank(ctx, 4, "eb_r4")
        t0 = time.time()
        mdl, v, info = EB.fit_rc_eb_gmm(eb["Gtr"], eb["rtr"], eb["Gva"], eb["rva"], Ks=cfg.get("eb_Ks", (16, 32)),
                                        restarts=cfg.get("eb_restarts", 4), steps=cfg.get("eb_steps", 3000), seed=ctx["seed"])
        ctx["diag"]["nll_rc_eb_gmm_r4"], ctx["diag"]["K_rc_eb_gmm_r4"] = v, info["K"]
        ctx["log"](f"  rc_eb_gmm_r4 fit {time.time() - t0:.0f}s K={info['K']} heldout-nll {v:.4f}")
        xi = EB.posterior_xi(mdl, eb["Gs"][0], eb["r"])
        ctx["record"](arm, ctx["from_delta"](PL._xi_delta(ctx, eb["Gs"][1:], xi)))
    elif arm == "rc_eb_gmm_b4":
        _eb_b4(ctx, arm)
    elif arm == "hh_binned_nug_exm":
        _hh_nug_exact_mean(ctx, arm)
    else:
        return _orig["run"](ctx, arm)


def install():
    if _orig:
        return
    _orig["run"] = PL.run_paper_arm
    PL.run_paper_arm = run_arm
    PL.PAPER_ARMS = set(PL.PAPER_ARMS) | NEW_ARMS
