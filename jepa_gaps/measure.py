"""Measurements P1-P5 on LeWM Push-T. Each subcommand writes OUT/p<k>.json.

Conventions (see PLAN.md): model step = 5 env steps; context = frames s-10, s-5, s with the action blocks leaving
them; probe reads agent (x,y), block (x,y), cos/sin of block angle from a latent; errors are block-position px.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import common as C  # noqa: E402

HS = (1, 2, 5, 10)
BLACK, WHITE = (0, 0, 0), (255, 255, 255)


# ----------------------------------------------------------------------------- shared
class Ctx:
    def __init__(self, args):
        C.set_threads(args.threads)
        self.args = args
        self.tab = C.lance_table()
        self.idx = C.episode_index(self.tab)
        self.probe_eps, self.test_eps = C.split_episodes(0)
        if args.max_eps:
            self.test_eps = self.test_eps[: args.max_eps]
        self.probe = C.Probe()
        self.probe.load_state_dict(torch.load(C.OUT / "probe.pt", weights_only=True))
        self.probe.eval()
        self.model = C.build_lewm()

    def episode(self, ep):
        lat = C.load_latents(ep)
        st, ac = C.episode_arrays(self.tab, self.idx, ep)
        return lat, st, ac.astype(np.float64)

    def block(self, z):
        return self.probe.read(z)[:, 2:4]

    def roll(self, ctx, past, cand, bs=1024):
        """ctx (N,3,192), past (N,2,10), cand (N,T,10) -> predicted latents (N,3+T,192)."""
        out = []
        for i in range(0, len(ctx), bs):
            out.append(C.rollout(self.model, torch.from_numpy(np.ascontiguousarray(ctx[i:i + bs])),
                                 torch.from_numpy(np.ascontiguousarray(past[i:i + bs])),
                                 torch.from_numpy(np.ascontiguousarray(cand[i:i + bs]))).numpy())
        return np.concatenate(out)

    def inputs(self, lat, ac, ss, T):
        """Context latents and action blocks for starts ss (array of frame indices)."""
        ctx = np.stack([lat[ss - 10], lat[ss - 5], lat[ss]], 1)
        past = np.stack([C.action_blocks(ac, s - 10, 2) for s in ss])
        cand = np.stack([C.action_blocks(ac, s, T) for s in ss])
        return ctx, past, cand

    def render_enc(self, env, states, look=None):
        """Encode simulator renders of 7-d states under a look dict {'agent','block','background'}."""
        set_look(env, **(look or {}))
        frames = np.stack([C.render_state(env, s) for s in states])
        set_look(env)
        return C.encode(self.model, frames)


def set_look(env, agent=None, block=None, background=None):
    """Set colours of agent/block/background for rendering (None = the default look)."""
    vs = env.variation_space
    for space, col in [(vs["agent"]["color"], agent), (vs["block"]["color"], block),
                       (vs["background"]["color"], background)]:
        space._value = np.array(col, dtype=np.uint8) if col is not None else space.init_value


def save(name, obj):
    C.OUT.mkdir(parents=True, exist_ok=True)
    (C.OUT / name).write_text(json.dumps(obj, indent=1))
    print(json.dumps(obj, indent=1), flush=True)


def summary_E(ep, Es, Em, Ec):
    """Shared summary for error-based problems: means, median, share and gap with cluster CI."""
    Es, Em, Ec, ep = map(np.asarray, (Es, Em, Ec, ep))
    point, lo, hi = C.boot_fn(ep, [Es, Em, Ec], lambda m: (m[0] - m[1]) / (m[0] - m[2]))
    return {
        "n_starts": int(len(Es)), "n_episodes": int(len(np.unique(ep))),
        "E_simple_mean": float(Es.mean()), "E_model_mean": float(Em.mean()), "E_ceiling_mean": float(Ec.mean()),
        "E_simple_median": float(np.median(Es)), "E_model_median": float(np.median(Em)),
        "E_ceiling_median": float(np.median(Ec)),
        "share": point, "share_ci95": [lo, hi], "gap": 1 - point, "gap_ci95": [1 - hi, 1 - lo],
    }


# ----------------------------------------------------------------------------- P1
def cmd_p1(ctx):
    t0 = time.time()
    rows = {"ep": [], "h": [], "Es": [], "Em": [], "Ec": [], "motion": []}
    for ep in ctx.test_eps:
        lat, st, ac = ctx.episode(ep)
        L = len(st)
        ss = np.arange(10, L - 50)
        if len(ss) == 0:
            continue
        pl = ctx.probe.read(lat)
        c, p, cand = ctx.inputs(lat, ac, ss, 10)
        out = ctx.roll(c, p, cand)
        for h in HS:
            tt = ss + 5 * h
            true = st[tt, 2:4]
            rows["ep"] += [ep] * len(ss); rows["h"] += [h] * len(ss)
            rows["Em"] += list(np.linalg.norm(ctx.block(out[:, 2 + h]) - true, axis=1))
            rows["Ec"] += list(np.linalg.norm(ctx.block(lat[tt]) - true, axis=1))
            rows["Es"] += list(np.linalg.norm(pl[ss, 2:4] - true, axis=1))
            rows["motion"] += list(np.linalg.norm(true - st[ss, 2:4], axis=1))
    R = {k: np.asarray(v) for k, v in rows.items()}
    res = {"problem": "P1 long rollouts", "units": "px block position", "by_horizon": {}}
    keep = R["motion"] >= 20
    for h in HS:
        m = (R["h"] == h) & keep
        res["by_horizon"][str(h)] = summary_E(R["ep"][m], R["Es"][m], R["Em"][m], R["Ec"][m])
        res["by_horizon"][str(h)]["starts_all_motion"] = int((R["h"] == h).sum())
    res["pooled"] = summary_E(R["ep"][keep], R["Es"][keep], R["Em"][keep], R["Ec"][keep])
    res["selection"] = "starts with true block displacement >= 20 px over the horizon window"
    res["runtime_s"] = time.time() - t0
    save("p1.json", res)


# ----------------------------------------------------------------------------- start sampling for P3-P5
def sample_starts(ctx, H, per_ep, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for ep in ctx.test_eps:
        L = ctx.idx[ep][1]
        ss = np.arange(10, L - 5 * H)
        if len(ss) == 0:
            continue
        pick = rng.choice(ss, min(per_ep, len(ss)), replace=False) if per_ep else ss
        out += [(ep, int(s)) for s in np.sort(pick)]
    return out


# ----------------------------------------------------------------------------- P2
def cmd_p2(ctx):
    t0 = time.time()
    env = C.make_env()
    rng = np.random.default_rng(3)
    grid = np.array([(dx, dy) for dx in np.linspace(-10, 10, 9) for dy in np.linspace(-10, 10, 9)])  # px, target shift
    gd = np.linalg.norm(grid[:, None] - grid[None], axis=-1)  # pairwise offset size
    main, ctrl = [], []
    n_starts = 0
    for ep in ctx.test_eps:
        lat, st, ac = ctx.episode(ep)
        L = len(st)
        cands = [s for s in range(10, L - 25) if np.linalg.norm(st[s, :2] - st[s, 2:4]) <= 80]
        if not cands:
            continue
        chosen = rng.choice(cands, min(ctx.args.per_ep, len(cands)), replace=False)
        for s in chosen:
            n_starts += 1
            A = ac[s:s + 25]
            disp = np.empty(len(grid)); finals = np.empty((len(grid), 7))
            for k, d in enumerate(grid):
                tr = C.sim_run(env, st[s], A + d / 100.0)
                disp[k] = np.linalg.norm(tr[25, 2:4] - tr[0, 2:4]); finals[k] = tr[25]
            mov = disp >= 20; still = disp < 2
            ii, jj = np.triu_indices(len(grid), 1)
            ok = gd[ii, jj] <= 10
            ii, jj = ii[ok], jj[ok]
            main_idx = np.flatnonzero((mov[ii] & still[jj]) | (still[ii] & mov[jj]))
            ctrl_idx = np.flatnonzero((mov[ii] & mov[jj]) | (still[ii] & still[jj]))
            pick_m = rng.permutation(main_idx)[:3]
            pick_c = rng.permutation(ctrl_idx)[:3]
            if len(pick_m) + len(pick_c) == 0:
                continue
            need = sorted(set(list(ii[pick_m]) + list(jj[pick_m]) + list(ii[pick_c]) + list(jj[pick_c])))
            zs = lat[s]
            zb = ctx.block(zs[None])[0]
            ctx_lat = lat[[s - 10, s - 5, s]][None]
            past = C.action_blocks(ac, s - 10, 2)[None]
            pr = ctx.probe.read(zs[None])[0]
            res_k = {}
            for k in need:
                Am = A + grid[k] / 100.0
                cand = C.action_blocks(Am, 0, 5)[None]
                out = ctx.roll(ctx_lat, past, cand)[0]
                d_m = np.linalg.norm(ctx.block(out[7][None])[0] - zb)
                d_c = np.linalg.norm(ctx.block(ctx.render_enc(env, [finals[k]]))[0] - zb)
                st_p = np.array([pr[0], pr[1], pr[2], pr[3], np.arctan2(pr[5], pr[4]), 0.0, 0.0])
                tr = C.sim_run(env, st_p, Am)
                d_s = np.linalg.norm(tr[25, 2:4] - tr[0, 2:4])
                res_k[k] = (d_m, d_c, d_s)
            for lst, idx_pick, kind in ((main, pick_m, "main"), (ctrl, pick_c, "control")):
                for q in idx_pick:
                    i, j = ii[q], jj[q]
                    truth_i, truth_j = mov[i], mov[j]
                    rec = {"ep": int(ep), "s": int(s), "offset_i": grid[i].tolist(), "offset_j": grid[j].tolist(),
                           "disp_true": [float(disp[i]), float(disp[j])],
                           "truth_mov": [bool(truth_i), bool(truth_j)]}
                    for name, col in (("model", 0), ("ceiling", 1), ("simple", 2)):
                        dv = [res_k[i][col], res_k[j][col]]
                        rec["disp_" + name] = [float(x) for x in dv]
                        rec["right_" + name] = [bool((dv[0] >= 10) == truth_i), bool((dv[1] >= 10) == truth_j)]
                        rec["pair_" + name] = bool(rec["right_" + name][0] and rec["right_" + name][1])
                    lst.append(rec)
    def arr(recs, key):
        return np.array([r[key] for r in recs])
    def score_block(recs, label):
        if not recs:
            return {"n_pairs": 0}
        ep = np.array([r["ep"] for r in recs])
        cols = [np.array([r["pair_" + n] for r in recs], float) for n in ("model", "ceiling", "simple")]
        gap = C.boot_fn(ep, cols, lambda m: (m[1] - m[0]) / m[1])
        out = {"n_pairs": len(recs), "n_episodes": int(len(np.unique(ep))),
               "score_model": float(cols[0].mean()), "score_ceiling": float(cols[1].mean()),
               "score_simple": float(cols[2].mean()),
               "gap_(ceiling-model)/ceiling": gap[0]}
        out["gap_ci95"] = [float(gap[1]), float(gap[2])]
        out["model_score_ci95"] = list(C.boot_fn(ep, [cols[0]], lambda m: m[0])[1:])
        out["ceiling_score_ci95"] = list(C.boot_fn(ep, [cols[1]], lambda m: m[0])[1:])
        return out
    res = {"problem": "P2 small change, different outcome", "chance_score": 0.25, "starts": n_starts,
           "episodes_with_starts": int(len(set(r["ep"] for r in main + ctrl)))}
    res["main_pairs"] = score_block(main, "main")
    if main:
        pm = np.array([r["right_model"] for r in main])  # (N,2): (moving member, still member) order is i,j
        mv = np.array([r["truth_mov"] for r in main])
        pred_mov = np.array([r["disp_model"] for r in main]) >= 10
        mov_members = pred_mov[mv]; still_members = pred_mov[~mv]
        res["main_pairs"]["error_types"] = {
            "moving_member_predicted_still_rate": float(1 - mov_members.mean()),
            "still_member_predicted_moving_rate": float(still_members.mean()),
            "model_mean_predicted_disp_moving_px": float(np.mean(np.array([r["disp_model"] for r in main])[mv])),
            "model_mean_predicted_disp_still_px": float(np.mean(np.array([r["disp_model"] for r in main])[~mv])),
        }
    res["control_pairs"] = score_block(ctrl, "control")
    if ctrl:
        pat = []
        for r in ctrl:
            pm = np.array(r["disp_model"]) >= 10
            kind = "both_moving_truth" if r["truth_mov"][0] else "both_still_truth"
            pat.append((kind, "both_pred_moving" if pm.all() else ("both_pred_still" if (~pm).all() else "mixed")))
        summ = {}
        for kind in ("both_moving_truth", "both_still_truth"):
            pp = [p for k, p in pat if k == kind]
            summ[kind] = {"n": len(pp), **{t: float(np.mean([x == t for x in pp])) if pp else None
                                       for t in ("both_pred_moving", "both_pred_still", "mixed")}}
        res["control_pairs"]["pattern_by_truth"] = summ
    res["offset_grid_px"] = "9x9 grid, -10..10 px per axis, constant over the 25 env steps"
    res["classes"] = "moving: sim block displacement >= 20 px; still: < 2 px; threshold for model/simple/ceiling 10 px"
    res["runtime_s"] = time.time() - t0
    save("p2.json", res)


# ----------------------------------------------------------------------------- P3
def cmd_p3(ctx):
    from sklearn.metrics import roc_auc_score
    t0 = time.time()
    K_NOISE, K_DROP, SIG = 8, 8, 0.1
    rng = np.random.default_rng(0)
    train_lat = np.concatenate([C.load_latents(e) for e in ctx.probe_eps])
    bank = torch.from_numpy(train_lat[rng.choice(len(train_lat), min(60000, len(train_lat)), replace=False)])
    lat_sd = torch.from_numpy(train_lat.std(0))
    rows = []  # (ep, E_final, signals dict)
    for ep in ctx.test_eps:
        lat, st, ac = ctx.episode(ep)
        L = len(st)
        ss = np.arange(10, L - 25)
        if len(ss) == 0:
            continue
        pl = ctx.probe.read(lat)
        c, p, cand = ctx.inputs(lat, ac, ss, 5)
        out = ctx.roll(c, p, cand)
        zf = out[:, 7]
        Ef = np.linalg.norm(ctx.block(zf) - st[ss + 25, 2:4], axis=1)
        # (a) latent-noise sensitivity: perturb context latents, measure change of predicted final latent
        torch.manual_seed(ep)
        base = torch.from_numpy(zf)
        sens = []
        for _ in range(K_NOISE):
            noise = torch.randn(c.shape) * lat_sd * SIG
            sens.append(torch.from_numpy(ctx.roll(c + noise.numpy(), p, cand)[:, 7]) - base)
        sens = torch.stack(sens).norm(dim=-1).mean(0).numpy()
        # (b) MC-dropout disagreement: predictor dropout on, K stochastic rollouts
        ctx.model.predictor.train()
        drops = []
        for _ in range(K_DROP):
            drops.append(ctx.roll(c, p, cand)[:, 7])
        ctx.model.predictor.eval()
        drops = np.stack(drops)
        drop_dis = np.linalg.norm(drops - drops.mean(0), axis=-1).mean(0)
        # (c) distance of predicted final latent to training latents (mean of 10 nearest)
        d = torch.cdist(base, bank)
        knn = d.topk(10, largest=False).values.mean(1).numpy()
        # simple signals
        act_norm = np.array([np.linalg.norm(ac[s:s + 25], axis=1).mean() for s in ss])
        pred_disp = np.linalg.norm(ctx.block(zf) - ctx.block(c[:, 2]), axis=1)
        rows.append((ep, Ef, dict(sensitivity=sens, mc_dropout=drop_dis, knn_distance=knn,
                                  action_norm=act_norm, predicted_block_displacement=pred_disp)))
    ep_all = np.concatenate([np.full(len(r[1]), r[0]) for r in rows])
    E = np.concatenate([r[1] for r in rows])
    sig_names = list(rows[0][2].keys())
    S = {k: np.concatenate([r[2][k] for r in rows]) for k in sig_names}
    fail = E >= np.quantile(E, 0.8)
    res = {"problem": "P3 knowing when it is wrong", "n_starts": int(len(E)), "n_episodes": len(rows),
           "failure_def": "top 20% of 5-step final block error (px)", "fail_threshold_px": float(np.quantile(E, 0.8)),
           "failure_rate": float(fail.mean()), "signals": {}}

    def auc(idx, k):
        return roc_auc_score(fail[idx], S[k][idx])

    for k in sig_names:
        point = auc(np.arange(len(E)), k)
        rng2 = np.random.default_rng(1)
        eps_u = np.unique(ep_all)
        boots = []
        for _ in range(500):
            pick = rng2.choice(eps_u, len(eps_u))
            idx = np.concatenate([np.flatnonzero(ep_all == e) for e in pick])
            if fail[idx].any() and (~fail[idx]).any():
                boots.append(auc(idx, k))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        res["signals"][k] = {"auroc": float(point), "auroc_ci95": [float(lo), float(hi)],
                             "kind": "simple" if k in ("action_norm", "predicted_block_displacement") else "model"}
    model_keys = [k for k in sig_names if res["signals"][k]["kind"] == "model"]
    best_all = max(res["signals"], key=lambda k: abs(res["signals"][k]["auroc"] - 0.5))
    best_model = max(model_keys, key=lambda k: abs(res["signals"][k]["auroc"] - 0.5))
    a_all = max(res["signals"][best_all]["auroc"], 1 - res["signals"][best_all]["auroc"])
    a_mod = max(res["signals"][best_model]["auroc"], 1 - res["signals"][best_model]["auroc"])
    res["best_signal_all"] = best_all
    res["gap_using_best_of_all_signals"] = float(1 - (a_all - 0.5) / 0.5)
    res["best_model_signal"] = best_model
    res["gap_using_best_model_signal"] = float(1 - (a_mod - 0.5) / 0.5)
    res["note"] = ("AUROC oriented as max(AUC, 1-AUC) for the gap. Epoch-checkpoint disagreement not used: "
                   "history checkpoints use a different parameter layout (see report). MC-dropout used instead.")
    res["runtime_s"] = time.time() - t0
    save("p3.json", res)


# ----------------------------------------------------------------------------- P4 and P5 (rendered contexts)
def cmd_p4(ctx):
    t0 = time.time()
    env = C.make_env()
    starts = sample_starts(ctx, 5, per_ep=ctx.args.per_ep, seed=2)
    R = {v: {"ep": [], "h": [], "Es": [], "Em": [], "Ec": [], "motion": []} for v in ("hide_last1", "hide_last2")}
    cache = {}
    for ep in sorted(set(e for e, _ in starts)):
        cache[ep] = ctx.episode(ep)
    for ep, s in starts:
        lat, st, ac = cache[ep]
        ss = np.array([s])
        c_vis, p, cand = ctx.inputs(lat, ac, ss, 5)
        out_vis = ctx.roll(c_vis, p, cand)[0]
        hid = {"hide_last1": [s], "hide_last2": [s - 5, s]}
        for v, hidden in hid.items():
            c = c_vis.copy()
            last_vis = lat[s - 10] if v == "hide_last2" else lat[s - 5]
            for t in hidden:
                c[0, [s - 10, s - 5, s].index(t)] = ctx.render_enc(env, [st[t]], look={"block": WHITE})[0]
            out = ctx.roll(c, p, cand)[0]
            for h in (1, 5):
                tt = s + 5 * h
                true = st[tt, 2:4]
                R[v]["ep"].append(ep); R[v]["h"].append(h)
                R[v]["Em"].append(np.linalg.norm(ctx.block(out[2 + h][None])[0] - true))
                R[v]["Ec"].append(np.linalg.norm(ctx.block(out_vis[2 + h][None])[0] - true))
                R[v]["Es"].append(np.linalg.norm(ctx.block(last_vis[None])[0] - true))
                R[v]["motion"].append(np.linalg.norm(true - st[s, 2:4]))
    res = {"problem": "P4 object out of view", "units": "px block position", "variants": {}}
    for v in R:
        A = {k: np.asarray(x) for k, x in R[v].items()}
        res["variants"][v] = {}
        for h in (1, 5):
            m = A["h"] == h
            res["variants"][v][f"h{h}"] = summary_E(A["ep"][m], A["Es"][m], A["Em"][m], A["Ec"][m])
            mm = m & (A["motion"] >= 20)
            res["variants"][v][f"h{h}_moving_starts_only"] = summary_E(A["ep"][mm], A["Es"][mm], A["Em"][mm], A["Ec"][mm])
    res["starts_per_episode"] = ctx.args.per_ep
    res["simple_definition"] = "probe reading of the last visible context frame (block at its last visible place)"
    res["runtime_s"] = time.time() - t0
    save("p4.json", res)


LOOKS = {
    "render_standard": {},
    "agent_red": {"agent": (255, 0, 0)}, "agent_black": {"agent": BLACK},
    "block_orange": {"block": (255, 140, 0)}, "block_purple": {"block": (128, 0, 128)},
    "background_black": {"background": BLACK}, "background_lightyellow": {"background": (255, 255, 200)},
}


def cmd_p5(ctx):
    t0 = time.time()
    env = C.make_env()
    starts = sample_starts(ctx, 5, per_ep=ctx.args.per_ep, seed=2)
    cache = {ep: ctx.episode(ep) for ep in sorted(set(e for e, _ in starts))}
    R = {v: {"ep": [], "Es": [], "Em": [], "Ec": []} for v in LOOKS}
    for ep, s in starts:
        lat, st, ac = cache[ep]
        ss = np.array([s])
        c_std, p, cand = ctx.inputs(lat, ac, ss, 5)
        out_std = ctx.roll(c_std, p, cand)[0]
        true = st[s + 25, 2:4]
        Ec = np.linalg.norm(ctx.block(out_std[7][None])[0] - true)
        for v, look in LOOKS.items():
            c = ctx.render_enc(env, [st[s - 10], st[s - 5], st[s]], look=look)[None]
            out = ctx.roll(c, p, cand)[0]
            R[v]["ep"].append(ep)
            R[v]["Em"].append(np.linalg.norm(ctx.block(out[7][None])[0] - true))
            R[v]["Es"].append(np.linalg.norm(ctx.block(c[0, 2][None])[0] - true))
            R[v]["Ec"].append(Ec)
    res = {"problem": "P5 changed look, same physics", "units": "px block position, horizon 5", "variants": {}}
    for v in LOOKS:
        A = {k: np.asarray(x) for k, x in R[v].items()}
        res["variants"][v] = summary_E(A["ep"], A["Es"], A["Em"], A["Ec"])
    res["note"] = ("render_standard re-renders the standard look through the simulator, as a control for the "
                   "rendering path: its E_model should match E_ceiling")
    res["starts_per_episode"] = ctx.args.per_ep
    res["runtime_s"] = time.time() - t0
    save("p5.json", res)


def cmd_p5check(ctx):
    """Readout bias under each look: probe error on renders of TRUE states (known positions), no model involved."""
    t0 = time.time()
    env = C.make_env()
    starts = sample_starts(ctx, 5, per_ep=ctx.args.per_ep, seed=2)
    cache = {ep: ctx.episode(ep) for ep in sorted(set(e for e, _ in starts))}
    res = {"problem": "P5 readout check: probe error on renders of true states under each look",
           "units": "px block position", "variants": {}}
    for v, look in LOOKS.items():
        errs = []
        for ep, s in starts:
            _, st, _ = cache[ep]
            z = ctx.render_enc(env, [st[s]], look=look)
            errs.append(np.linalg.norm(ctx.block(z)[0] - st[s, 2:4]))
        errs = np.asarray(errs)
        res["variants"][v] = {"n": int(len(errs)), "block_err_median_px": float(np.median(errs)),
                              "block_err_mean_px": float(errs.mean()),
                              "block_err_p95_px": float(np.percentile(errs, 95))}
    res["runtime_s"] = time.time() - t0
    save("p5_probe_check.json", res)


def cmd_p5latent(ctx):
    """Readout-free version of P5: errors in latent space (MSE) against the encoder's own view of the TRUE
    future frame rendered with the same look. No probe is involved."""
    t0 = time.time()
    env = C.make_env()
    starts = sample_starts(ctx, 5, per_ep=ctx.args.per_ep, seed=2)
    cache = {ep: ctx.episode(ep) for ep in sorted(set(e for e, _ in starts))}
    R = {v: {"ep": [], "still": [], "model": [], "ceil": []} for v in LOOKS}
    for ep, s in starts:
        lat, st, ac = cache[ep]
        ss = np.array([s])
        c_std, p, cand = ctx.inputs(lat, ac, ss, 5)
        out_std = ctx.roll(c_std, p, cand)[0]
        truth_std = lat[s + 25]
        ceil = float(((out_std[7] - truth_std) ** 2).mean())
        for v, look in LOOKS.items():
            z = ctx.render_enc(env, [st[s - 10], st[s - 5], st[s], st[s + 25]], look=look)
            c, truth = z[None, :3], z[3]
            out = ctx.roll(c, p, cand)[0]
            R[v]["ep"].append(ep)
            R[v]["model"].append(float(((out[7] - truth) ** 2).mean()))
            R[v]["still"].append(float(((c[0, 2] - truth) ** 2).mean()))
            R[v]["ceil"].append(ceil)
    res = {"problem": "P5 readout-free: latent MSE to the encoder's view of the true future, same look",
           "units": "mean squared latent error, horizon 5", "variants": {}}
    for v in LOOKS:
        A = {k: np.asarray(x) for k, x in R[v].items()}
        share, lo, hi = C.boot_fn(A["ep"], [A["still"], A["model"], A["ceil"]], lambda m: (m[0] - m[1]) / (m[0] - m[2]))
        res["variants"][v] = {"n_starts": int(len(A["ep"])), "n_episodes": int(len(np.unique(A["ep"]))),
                              "L_simple_still_mean": float(A["still"].mean()),
                              "L_model_mean": float(A["model"].mean()), "L_ceiling_std_mean": float(A["ceil"].mean()),
                              "share": share, "share_ci95": [lo, hi], "gap": 1 - share, "gap_ci95": [1 - hi, 1 - lo]}
    res["runtime_s"] = time.time() - t0
    save("p5_latent.json", res)


def cmd_p4latent(ctx):
    """Readout-free version of P4: latent MSE to the encoded REAL future frame (block visible)."""
    t0 = time.time()
    env = C.make_env()
    starts = sample_starts(ctx, 5, per_ep=ctx.args.per_ep, seed=2)
    R = {v: {"ep": [], "h": [], "still": [], "model": [], "ceil": []} for v in ("hide_last1", "hide_last2")}
    cache = {ep: ctx.episode(ep) for ep in sorted(set(e for e, _ in starts))}
    for ep, s in starts:
        lat, st, ac = cache[ep]
        ss = np.array([s])
        c_vis, p, cand = ctx.inputs(lat, ac, ss, 5)
        out_vis = ctx.roll(c_vis, p, cand)[0]
        for v, hidden in {"hide_last1": [s], "hide_last2": [s - 5, s]}.items():
            c = c_vis.copy()
            last_vis = lat[s - 10] if v == "hide_last2" else lat[s - 5]
            for t in hidden:
                c[0, [s - 10, s - 5, s].index(t)] = ctx.render_enc(env, [st[t]], look={"block": WHITE})[0]
            out = ctx.roll(c, p, cand)[0]
            for h in (1, 5):
                truth = lat[s + 5 * h]
                R[v]["ep"].append(ep); R[v]["h"].append(h)
                R[v]["model"].append(float(((out[2 + h] - truth) ** 2).mean()))
                R[v]["ceil"].append(float(((out_vis[2 + h] - truth) ** 2).mean()))
                R[v]["still"].append(float(((last_vis - truth) ** 2).mean()))
    res = {"problem": "P4 readout-free: latent MSE to the encoded real future frame (block visible)",
           "units": "mean squared latent error", "variants": {}}
    for v in R:
        A = {k: np.asarray(x) for k, x in R[v].items()}
        res["variants"][v] = {}
        for h in (1, 5):
            m = A["h"] == h
            share, lo, hi = C.boot_fn(A["ep"][m], [A["still"][m], A["model"][m], A["ceil"][m]],
                                      lambda q: (q[0] - q[1]) / (q[0] - q[2]))
            res["variants"][v][f"h{h}"] = {
                "n_starts": int(m.sum()), "L_simple_mean": float(A["still"][m].mean()),
                "L_model_mean": float(A["model"][m].mean()), "L_ceiling_mean": float(A["ceil"][m].mean()),
                "share": share, "share_ci95": [lo, hi], "gap": 1 - share, "gap_ci95": [1 - hi, 1 - lo]}
    res["runtime_s"] = time.time() - t0
    save("p4_latent.json", res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["p1", "p2", "p3", "p4", "p5", "p5check", "p5latent", "p4latent"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-eps", type=int, default=0)
    ap.add_argument("--per-ep", type=int, default=10)
    args = ap.parse_args()
    ctx = Ctx(args)
    globals()["cmd_" + args.cmd](ctx)


if __name__ == "__main__":
    main()
