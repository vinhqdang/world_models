"""One seed of the show experiment (see PLAN.md).

usage: python3 run.py --seed S --out DIR [--final] [--ceiling-only --tasks original --cem N,ITERS,ELITE]

Seeds 1 to 5 are the final seeds and need --final; they are not run during development.
Writes DIR/seed<S>.json once (atomically; skipped if present) and DIR/weights_seed<S>.pt, so later stages can be rerun.
Env THREADS sets the torch threads (default 1).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

import pairs as P

TASK_IDX = {t: i for i, t in enumerate(P.TASKS)}
ARM_IDX = {a: i for i, a in enumerate(P.ARMS)}


class Ctx:
    pass


def log(*a):
    print(*a, flush=True)


def build_context(seed, enc, pred, timings):
    t0 = time.time()
    rng = np.random.default_rng(seed + 100000)
    s_p, e_p = P.play_pairs(rng, P.N_PLAY)
    s_v, e_v = P.play_pairs(rng, P.N_VAL)
    zb_p, za_p = P.encode_pos(enc, s_p), P.encode_pos(enc, e_p)
    zb_v, za_v = P.encode_pos(enc, s_v), P.encode_pos(enc, e_v)
    ctx = Ctx()
    ctx.enc, ctx.pred = enc, pred
    # readout of positions (labels; used by the ceiling and for the R2 report only)
    W = P.fit_readout(zb_p, za_p, s_p, e_p)
    ctx.readout_r2 = P.r2_per_coord(W, zb_v, za_v, s_v, e_v).tolist()
    # dead-direction removal (play only) and the learned reduced latent
    V, ev = P.fit_removal(zb_p, za_p)
    ctx.spectrum = (ev / ev[0]).tolist()
    ctx.k = V.shape[1]
    Z_play = np.r_[zb_p, za_p]
    ctx.R_learn = P.Reducer(V, 0., Z_play)
    ctx.R_ceil = P.Reducer(W[:P.D], W[P.D], Z_play)
    img_p = P.render(np.r_[s_p, e_p]).reshape(2 * P.N_PLAY, -1)
    Vp, cp = P.fit_pca(img_p, ctx.k)
    ctx.R_pca = P.Reducer(Vp, cp, img_p)
    ctx.st, ctx.alt = {}, {}
    for key, Rb, Ra in (("learn", ctx.R_learn(zb_p), ctx.R_learn(za_p)),
                        ("ceil", ctx.R_ceil(zb_p), ctx.R_ceil(za_p)),
                        ("pca", ctx.R_pca(img_p[:P.N_PLAY]), ctx.R_pca(img_p[P.N_PLAY:]))):
        ctx.st[key] = P.play_stats(Rb, Ra)
        ctx.alt[key] = Ra[:P.N_ALT]
    # shared pool of random candidate end images (positions only used for success checks)
    ctx.pool_p = rng.uniform(-1, 1, (P.N_POOL, 6))
    pool_raw = P.encode_pos(enc, ctx.pool_p)
    ctx.pool_feat = {"learn": ctx.R_learn(pool_raw), "ceil": ctx.R_ceil(pool_raw),
                     "pca": ctx.R_pca(P.render(ctx.pool_p).reshape(P.N_POOL, -1))}
    timings["context"] = time.time() - t0
    return ctx


def reduced_all(ctx, pos):
    """positions (m, 6) -> reduced features of the three representations, each (m, k)."""
    raw = P.encode_pos(ctx.enc, pos)
    return {"learn": ctx.R_learn(raw), "ceil": ctx.R_ceil(raw),
            "pca": ctx.R_pca(P.render(pos).reshape(len(pos), -1))}


def picked_only(zb, za, st, alt):
    cands, choice = P.fit_candidates(zb, za, st, alt, P.COMBOS)
    return P.select_cost(cands, choice), choice


def eval_task(ctx, task, n, S, seed, cfg, ceiling_only, timings):
    t0 = time.time()
    rng = np.random.default_rng([seed, TASK_IDX[task], n])
    ex_s, ex_e = P.example_pairs(task, rng, S, n)
    test_s = P.starts(task, rng, S)
    raw_s = P.encode_pos(ctx.enc, ex_s.reshape(-1, 6)).reshape(S, n, -1)
    raw_e = P.encode_pos(ctx.enc, ex_e.reshape(-1, 6)).reshape(S, n, -1)
    zb, za = ctx.R_learn(raw_s), ctx.R_learn(raw_e)
    out = {"success": {}, "picked": None}
    arms_fn = {}
    if not ceiling_only:
        arms, diag = P.build_arms(zb, za, ctx.st["learn"], ctx.alt["learn"], seed)
        arms_fn.update(arms)
        out["picked"] = np.bincount(diag["kind"], minlength=4).tolist()
        out["picked_lam"] = {str(l): int((diag["lam"] == l).sum()) for l in P.LAM_GRID}
        out["net"] = diag["net"]
    cfn, cchoice = picked_only(ctx.R_ceil(raw_s), ctx.R_ceil(raw_e), ctx.st["ceil"], ctx.alt["ceil"])
    arms_fn["ceiling"] = cfn
    if ceiling_only:
        out["picked_ceiling"] = np.bincount(P.kind_of(cchoice), minlength=4).tolist()
    arms_fn["true rule"] = P.true_rule_cost(task, ctx.R_ceil)
    reducer_of = {"ceiling": ctx.R_ceil, "true rule": ctx.R_ceil}
    for arm in P.ARMS:
        if arm not in arms_fn:
            continue
        ta = time.time()
        rng_arm = np.random.default_rng([seed, TASK_IDX[task], n, ARM_IDX[arm], 7])
        red = reducer_of.get(arm, ctx.R_learn)
        succ, _ = P.closed_loop(arms_fn[arm], red, ctx.enc, ctx.pred, test_s, task, rng_arm, cfg)
        out["success"][arm] = float(succ.mean() * 100)
        timings.setdefault("arms", {}).setdefault(arm, 0.)
        timings["arms"][arm] += time.time() - ta
    out["seconds"] = time.time() - t0
    return out


def ideal_task(ctx, task, seed, S, n=10):
    """Ideal search: among 2000 real end images of the same scene (1500 shared random, 500 near a correct end)."""
    rng = np.random.default_rng([seed, TASK_IDX[task], 999])
    ex_s, ex_e = P.example_pairs(task, rng, S, n)
    test_s = P.starts(task, rng, S)
    raw_s = P.encode_pos(ctx.enc, ex_s.reshape(-1, 6)).reshape(S, n, -1)
    raw_e = P.encode_pos(ctx.enc, ex_e.reshape(-1, 6)).reshape(S, n, -1)
    centre = P.ends(task, test_s, rng)
    near = np.clip(centre[:, None] + P.NEAR_SD * rng.normal(size=(S, P.N_NEAR, 6)), -1, 1)
    cand_pos = np.concatenate([np.broadcast_to(ctx.pool_p, (S, P.N_POOL, 6)), near], 1)
    near_feat = [reduced_all(ctx, near[s]) for s in range(S)]
    start_feat = reduced_all(ctx, test_s)
    res = {}
    for key, Rname in (("learned", "learn"), ("control", "pca")):
        if key == "learned":
            sb, se = ctx.R_learn(raw_s), ctx.R_learn(raw_e)
        else:
            sb = ctx.R_pca(P.render(ex_s.reshape(-1, 6)).reshape(S * n, -1)).reshape(S, n, -1)
            se = ctx.R_pca(P.render(ex_e.reshape(-1, 6)).reshape(S * n, -1)).reshape(S, n, -1)
        zt = start_feat[Rname]
        zc = np.concatenate([np.broadcast_to(ctx.pool_feat[Rname], (S, P.N_POOL, ctx.k)),
                             np.stack([nf[Rname] for nf in near_feat])], 1)
        cands, choice = P.fit_candidates(sb, se, ctx.st[Rname], ctx.alt[Rname], P.COMBOS)
        costs = np.stack([P.quadB(c, zt[:, None, :], zc) for c in cands])            # (combos, S, 2000)
        row = {}
        for kind in P.FORMS:                                                           # each form, lam by leave-one-out
            sub = [i for i, (kd, _) in enumerate(P.COMBOS) if kd == kind]
            cs, ch = P.fit_candidates(sb, se, ctx.st[Rname], ctx.alt[Rname], tuple(P.COMBOS[i] for i in sub))
            fk = P.select_cost(cs, ch)(zt, zc)
            idx = fk.argmin(1)
            row[kind] = float(P.success(task, test_s, cand_pos[np.arange(S), idx]).mean() * 100)
        idx = costs[choice, np.arange(S)].argmin(1)
        row["picked"] = float(P.success(task, test_s, cand_pos[np.arange(S), idx]).mean() * 100)
        row["picked_counts"] = np.bincount(P.kind_of(choice), minlength=4).tolist()
        res[key] = row
    return res


def write_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--ceiling-only", action="store_true", help="CEM sweep on the ceiling arm only")
    ap.add_argument("--tasks", default="all", choices=["all", "original"])
    ap.add_argument("--n", default="5,10,20")
    ap.add_argument("--scenes", type=int, default=50)
    ap.add_argument("--cem", default=None, help="N,ITERS,ELITE (default: frozen setting in pairs.py)")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("THREADS", 1)))
    final_seed = 1 <= args.seed <= 5
    if final_seed and not args.final:
        sys.exit("seeds 1 to 5 are final seeds: pass --final (not run during development)")
    if args.final and not final_seed:
        sys.exit("--final is only for seeds 1 to 5")
    cfg = dict(P.CEM_FROZEN)
    if args.cem:
        N, I, E = (int(x) for x in args.cem.split(","))
        cfg = dict(N=N, ITERS=I, ELITE=E)
    tasks = P.ORIGINAL_TASKS if args.tasks == "original" else P.TASKS
    ns = [int(x) for x in args.n.split(",")]
    os.makedirs(args.out, exist_ok=True)
    if args.ceiling_only:
        json_path = os.path.join(args.out, f"sweep_seed{args.seed}_N{cfg['N']}_I{cfg['ITERS']}_E{cfg['ELITE']}.json")
    else:
        json_path = os.path.join(args.out, f"seed{args.seed}.json")
    if os.path.exists(json_path):
        log(f"skip: {json_path} exists")
        return
    timings = {}
    w_path = os.path.join(args.out, f"weights_seed{args.seed}.pt")
    t0 = time.time()
    if os.path.exists(w_path):
        enc, pred = P.load_nets(w_path)
        timings["train"] = 0.
        log(f"loaded {w_path}")
    else:
        log(f"training seed {args.seed}")
        enc, pred, tt = P.train_world(args.seed, log=log)
        timings["train"] = tt
        P.save_nets(w_path, enc, pred)
    ctx = build_context(args.seed, enc, pred, timings)
    log(f"context k={ctx.k} readout R2 {np.round(ctx.readout_r2, 3)}")
    res = {"seed": args.seed, "config": dict(cfg=cfg, tasks=list(tasks), n=ns, scenes=args.scenes,
                                             ceiling_only=args.ceiling_only, D=P.D, remove=P.REMOVE, steps=P.STEPS),
           "success": {}, "picked": {}, "picked_ceiling": {}, "nets": {}, "readout_r2": ctx.readout_r2,
           "removal": {"k_kept": ctx.k, "spectrum": ctx.spectrum}}
    for n in ns:
        for task in tasks:
            r = eval_task(ctx, task, n, args.scenes, args.seed, cfg, args.ceiling_only, timings)
            for arm, v in r["success"].items():
                res["success"].setdefault(arm, {}).setdefault(str(n), {})[task] = v
            if r["picked"] is not None:
                res["picked"].setdefault(str(n), {})[task] = dict(zip(P.FORMS, r["picked"]))
                res.setdefault("picked_lam", {}).setdefault(str(n), {})[task] = r["picked_lam"]
                res["nets"].setdefault(str(n), {})[task] = r["net"]
            if "picked_ceiling" in r:
                res["picked_ceiling"].setdefault(str(n), {})[task] = dict(zip(P.FORMS, r["picked_ceiling"]))
            log(f"n={n} {task:9s} " + " ".join(f"{a[:8]}={v:.0f}" for a, v in r["success"].items())
                + f"  ({r['seconds']:.0f}s)")
    if not args.ceiling_only:
        res["ideal"] = {}
        ti = time.time()
        for task in tasks:
            r = ideal_task(ctx, task, args.seed, args.scenes)
            res["ideal"][task] = r
            log(f"ideal {task:9s} learned {r['learned']['picked']:.0f} control {r['control']['picked']:.0f}")
        timings["ideal"] = time.time() - ti
    timings["total"] = time.time() - t0
    res["timings"] = timings
    write_atomic(json_path, res)
    log(f"wrote {json_path} total {timings['total']:.0f}s")


if __name__ == "__main__":
    main()
