"""Two further naive arms, added in review before any test seed, and an optional stronger field.

goal_model : the model whose region holds the goal is used for everything.
relay      : no map between charts. Until the current image is typical for the goal's model, the current model steers to
             the shared frame s that minimises |z_c(x) - z_c(s)|^2 + |z_g(s) - z_g(goal)|^2, each distance in its own
             chart; then the goal's model takes over.

    python3 rivals.py --seed 901 --amp 1.5 --out <folder> --arms pooled goal_model relay chart_orth
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(1)
import merge as G, model as M, plan as P, run as R, world as W


@torch.no_grad()
def run_rival(kind, A, B, stats, shared, tasks, cfg, seed):
    models, st = [A, B], [stats["A"], stats["B"]]
    single = G.Ensemble(models, stats=st, switch=False)      # every row keeps its own model
    starts, goals = tasks["start"], tasks["goal"]
    T = len(starts)
    zg = [M.encode(m, W.render(goals)) for m in models]
    g = torch.stack([st[k].ratio(zg[k]) for k in (0, 1)], 1).argmin(1)
    zs = [M.encode(m, shared) for m in models]
    x, success, active = starts.copy(), np.zeros(T, bool), np.ones(T, bool)
    warm, last = torch.zeros(T, cfg.horizon, 2), g.clone()
    gen, wr = torch.Generator().manual_seed(seed), np.random.default_rng(seed)
    for _ in range(W.MAX_STEPS):
        idx = np.where(active)[0]
        if not idx.size:
            break
        zx = [M.encode(m, W.render(x[idx])) for m in models]
        r = torch.stack([st[k].ratio(zx[k]) for k in (0, 1)], 1)
        gi, rows = g[idx], torch.arange(len(idx))
        if kind == "goal_model":
            c = gi
        else:
            c = torch.where((r[rows, gi] <= 1.0) | (r.argmin(1) == gi), gi, 1 - gi)
        z = torch.stack(zx, 1)[rows, c]
        target = torch.stack(zg, 1)[idx][rows, gi]
        for i in torch.where(c != gi)[0].tolist():
            k, j = int(c[i]), int(gi[i])
            d = ((zs[k] - z[i]) ** 2).sum(1) + ((zs[j] - target[i]) ** 2).sum(1)
            target[i] = zs[k][d.argmin()]
        changed = c != last[idx]
        warm[idx[changed.numpy()]] = 0.0
        last[idx] = c
        mean = P.cem(single.step, single.cost_maker(target, c), z, c, warm[idx], cfg, gen)
        warm[idx] = R.shift_warm(mean)
        x[idx] = W.dynamics(x[idx], mean[:, 0].double().numpy(), wr)
        success |= (np.linalg.norm(x - goals, axis=1) < W.SUCCESS_RADIUS) & active
        active &= ~success
    return success


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--amp", type=float, default=1.5)
    p.add_argument("--out", required=True)
    p.add_argument("--arms", nargs="+", default=["pooled", "goal_model", "relay", "chart_orth"])
    a = p.parse_args()
    W.angle = lambda x: a.amp * np.sin(2 * np.pi * x[..., 0])
    cfg, seed = R.Config(), a.seed
    rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(9)]     # same streams as run.py
    lA, lB = W.collect_log(rng[0], "A", cfg.n_transitions), W.collect_log(rng[1], "B", cfg.n_transitions)
    shared, tasks = W.shared_frames(rng[2], 200).images, W.make_tasks(rng[4])
    th = M.init_model(seed)
    A, B = M.clone(th), M.clone(th)
    M.train(A, [lA.view()], cfg.steps, cfg.lam, seed + 11, batch=cfg.batch)
    M.train(B, [lB.view()], cfg.steps, cfg.lam, seed + 12, batch=cfg.batch)
    fr = {s: l.obs[:, :-1][l.valid] for s, l in (("A", lA), ("B", lB))}
    stats = {s: G.fit_stats(m, fr[s][rng[7].permutation(len(fr[s]))[:5000]]) for s, m in (("A", A), ("B", B))}
    res = {"seed": seed, "amp": a.amp}
    for name in a.arms:
        t = time.time()
        if name in ("goal_model", "relay"):
            f = run_rival(name, A, B, stats, shared, tasks, cfg.plan, seed + 100)
        else:
            if name == "pooled":
                m = M.clone(th)
                M.train(m, [lA.view(), lB.view()], 2 * cfg.steps, cfg.lam, seed + 13, batch=cfg.batch)
                arm = G.Ensemble([m])
            else:
                ab, ba = G.fit_maps(M.encode(A, shared), M.encode(B, shared), name.split("_")[1], seed + 21)
                arm = G.Ensemble([A, B], stats=[stats["A"], stats["B"]], maps={(0, 1): ab, (1, 0): ba}, switch=True)
            f = R.run_arm(arm, tasks, cfg.plan, seed + 100)
        res[name] = R.summarise(f, tasks["kind"])
        print(seed, a.amp, name, {k: v for k, v in res[name].items() if k != "flags"}, round(time.time() - t), flush=True)
    R.write_atomic(Path(a.out) / f"rivals_a{a.amp}_s{seed}.json", res)


if __name__ == "__main__":
    main()
