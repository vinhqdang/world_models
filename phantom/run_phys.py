"""Physics phantom test: build data caches, train planners, and write per-goal results.

  python run_phys.py --scene edge --stage data
  python run_phys.py --scene edge --stage train --kind P|Plong|M --n 50000 --seed 0 --threads 1
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import models
from scenes3d import SCENES, fingerprint, get_scene

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
RESULTS = os.path.join(HERE, "results_phys")

N_POOL = 50000
N_CTX = 10
N_REF = 4000
N_CAND = 10000
N_REACHED = 15
N_FREE = 15
N_HELD = 5000
N_NEIGH = 16
NEIGH_FRAC = 0.02
CAND_NS = (10, 100, 1000, 10000)
NEIGH_NS = (100, 10000)
STEPS = {"P": 20000, "M": 20000, "Plong": 80000}


def stream_base(scene):
    """Each scene gets its own block of seeds; stream b + k is used for one purpose only."""
    return 1000 * (list(SCENES).index(scene) + 1)


def cache_path(scene):
    return os.path.join(CACHE, f"{scene}_data.npz")


def run_data(a):
    s = get_scene(a.scene)
    lo, hi, d = s.lo, s.hi, s.dim
    b = stream_base(a.scene)
    rng = lambda k: np.random.default_rng(b + k)
    t0 = time.time()
    X = rng(1).uniform(lo, hi, (N_POOL, 5))
    Y = s.simulate(X, workers=a.workers)
    ym, ys = Y.mean(0), Y.std(0)
    xm, xs = X.mean(0), X.std(0)
    ctx = rng(2).uniform(lo[:2], hi[:2], (N_CTX, 2))
    ref_u = rng(3).uniform(lo[2:], hi[2:], (N_CTX, N_REF, 3))
    ref_y = s.simulate(np.concatenate([np.repeat(ctx[:, None], N_REF, 1), ref_u], -1).reshape(-1, 5),
                       workers=a.workers).reshape(N_CTX, N_REF, d)
    cand = rng(4).uniform(lo[2:], hi[2:], (N_CTX, N_CAND, 3))
    hidden = rng(5).uniform(lo[2:], hi[2:], (N_CTX, N_REACHED, 3))
    hidden_y = s.simulate(np.concatenate([np.repeat(ctx[:, None], N_REACHED, 1), hidden], -1).reshape(-1, 5),
                          workers=a.workers).reshape(N_CTX, N_REACHED, d)
    p5, p95 = np.percentile(Y, [5, 95], axis=0)
    free = rng(6).uniform(p5, p95, (N_CTX, N_FREE, d))
    goals = np.concatenate([hidden_y, free], 1)
    goal_type = np.array([0] * N_REACHED + [1] * N_FREE)  # 0 reached, 1 free
    X_ho = rng(7).uniform(lo, hi, (N_HELD, 5))
    Y_ho = s.simulate(X_ho, workers=a.workers)
    arrays = dict(X=X, Y=Y, xm=xm, xs=xs, ym=ym, ys=ys, ctx=ctx, ref_y=ref_y, cand=cand, goals=goals,
                  goal_type=goal_type, X_ho=X_ho, Y_ho=Y_ho, lo=lo, hi=hi, fingerprint=np.array(fingerprint()))
    assert all(np.isfinite(v).all() for v in arrays.values() if v.dtype.kind == "f")
    os.makedirs(CACHE, exist_ok=True)
    np.savez(cache_path(a.scene), **arrays)
    print(f"{a.scene}: data cache written in {time.time() - t0:.0f} s -> {cache_path(a.scene)}")


def real_costs(Yout, goals, ys):
    """Chosen-action cost: Euclidean distance in standardised outcome units."""
    return np.linalg.norm((Yout - goals) / ys, axis=-1)


def run_train(a):
    torch.set_num_threads(a.threads)
    t0 = time.time()
    D = np.load(cache_path(a.scene))
    assert str(D["fingerprint"]) == fingerprint(), "data cache was made by another simulator version: rebuild it"
    s = get_scene(a.scene)
    lo, hi, d = s.lo, s.hi, s.dim
    xm, xs, ym, ys = D["xm"], D["xs"], D["ym"], D["ys"]
    ctx, cand, goals_raw = D["ctx"], D["cand"], D["goals"]
    n_ctx, n_goal = goals_raw.shape[:2]
    tag = f"{a.scene} {a.kind} n={a.n} seed={a.seed}"
    log = lambda msg: print(f"[{tag}] {msg}", flush=True)

    n = a.n
    Xs = (D["X"][:n] - xm) / xs
    Ys = (D["Y"][:n] - ym) / ys
    steps = a.steps or STEPS[a.kind]
    net = models.train("M" if a.kind == "M" else "P", Xs, Ys, steps, a.seed, log=log)
    t_train = time.time() - t0

    Xh = (D["X_ho"] - xm) / xs
    Yh = (D["Y_ho"] - ym) / ys
    if a.kind == "M":
        mse = float(((models.predict_mean(net, Xh, d) - Yh) ** 2).mean())
    else:
        mse = float(((models.predict_point(net, Xh) - Yh) ** 2).mean())
    log(f"held-out standardised MSE {mse:.4f}, training {t_train:.0f} s")

    planners = {"M": ["M"], "P": ["P", "Psmooth"], "Plong": ["Plong"]}[a.kind]
    z = models.fixed_normal_draws(d)
    offsets = models.smooth_offsets(lo[2:], hi[2:])
    goals_s = (goals_raw - ym) / ys
    pick = {p: {N: np.zeros((n_ctx, n_goal), int) for N in CAND_NS} for p in planners}
    pred_cost = {p: {N: np.zeros((n_ctx, n_goal)) for N in CAND_NS} for p in planners}
    ar = np.arange(n_goal)
    for i in range(n_ctx):
        U = cand[i]
        C = np.concatenate([np.repeat(ctx[i][None], N_CAND, 0), U], 1)
        cost = {}
        if a.kind == "M":
            with torch.no_grad():
                out = net(torch.as_tensor((C - xm) / xs, dtype=torch.float32))
                gt = torch.as_tensor(goals_s[i], dtype=torch.float32)
                cost["M"] = torch.stack([models.mixture_expected_cost(out, g, z, d) for g in gt], 1).numpy()
        else:
            cost[planners[0]] = models.point_cost_matrix(net, ctx[i], U, goals_s[i], xm, xs)
            if a.kind == "P":
                cost["Psmooth"] = models.point_cost_matrix(net, ctx[i], U, goals_s[i], xm, xs,
                                                           offsets, lo[2:], hi[2:])
        for p in planners:
            for N in CAND_NS:
                idx = cost[p][:N].argmin(0)
                pick[p][N][i] = idx
                pred_cost[p][N][i] = cost[p][idx, ar]
    log("planning done")

    # real costs of every pick, and of the 16 neighbours of each pick for the two largest-signal N values
    rows = np.arange(n_ctx)[:, None]
    acts = {p: {N: np.concatenate([np.repeat(ctx[:, None], n_goal, 1), cand[rows, pick[p][N]]], -1)
                for N in CAND_NS} for p in planners}
    flat = np.concatenate([acts[p][N].reshape(-1, 5) for p in planners for N in CAND_NS])
    real_y = s.simulate(flat, workers=a.workers).reshape(len(planners), len(CAND_NS), n_ctx, n_goal, d)
    nb_rng = np.random.default_rng(stream_base(a.scene) + 8)
    span = (hi - lo)[2:] * NEIGH_FRAC
    near = {p: {} for p in planners}
    for p in planners:
        for N in NEIGH_NS:
            base_act = acts[p][N][:, :, 2:].reshape(-1, 3)
            off = nb_rng.uniform(-1, 1, (len(base_act), N_NEIGH, 3)) * span
            nb_u = np.clip(base_act[:, None, :] + off, lo[2:], hi[2:])
            nb_c = np.broadcast_to(acts[p][N][:, :, None, :2].reshape(-1, 1, 2), (len(base_act), N_NEIGH, 2))
            nb = np.concatenate([nb_c, nb_u], -1).reshape(-1, 5)
            nb_y = s.simulate(nb, workers=a.workers).reshape(len(base_act), N_NEIGH, d) / ys
            diff = nb_y[:, :, None, :] - nb_y[:, None, :, :]
            far = np.linalg.norm(diff, axis=-1).max((1, 2)) > 1.0
            near[p][N] = far.reshape(n_ctx, n_goal)
    log("simulation done")

    result = {"scene": a.scene, "kind": a.kind, "n": a.n, "seed": a.seed, "steps": steps,
              "fingerprint": fingerprint(),
              "heldout_mse": mse, "train_seconds": t_train,
              "goal_type": [int(t) for t in np.tile(D["goal_type"], n_ctx)],
              "planners": {}}
    for k, p in enumerate(planners):
        entry = {}
        for j, N in enumerate(CAND_NS):
            real = real_costs(real_y[k, j], goals_raw, ys)
            entry[str(N)] = {
                "real": np.round(real, 6).ravel().tolist(),
                "pred": np.round(pred_cost[p][N], 6).ravel().tolist(),
                "near": near[p][N].ravel().astype(int).tolist() if N in NEIGH_NS else None,
            }
        result["planners"][p] = entry
    os.makedirs(a.outdir, exist_ok=True)
    out = os.path.join(a.outdir, f"{a.scene}_{a.kind}_n{a.n}_s{a.seed}.json")
    with open(out, "w") as fh:
        json.dump(result, fh)
    log(f"wrote {out}; total {time.time() - t0:.0f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=list(SCENES))
    ap.add_argument("--stage", required=True, choices=["data", "train"])
    ap.add_argument("--kind", choices=["P", "Plong", "M"])
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1, help="simulator processes")
    ap.add_argument("--steps", type=int, default=0, help="override training steps (timing runs only)")
    ap.add_argument("--outdir", default=RESULTS)
    a = ap.parse_args()
    if a.stage == "data":
        run_data(a)
    else:
        if a.kind is None:
            ap.error("--kind is required for --stage train")
        run_train(a)


if __name__ == "__main__":
    main()
