"""Threshold check for P2: is the failure real, or only an effect of the 10 px cut?

For every start, all 81 action offsets are simulated and rolled out, and the full table of
true and predicted block displacement is stored. Scores that need no fixed threshold follow.
  python check_p2.py run SHARD NSHARDS OUT   (writes OUT/p2full_SHARD.npz)
  python check_p2.py score OUT
  python check_p2.py size OUT
  python check_p2.py controls OUT
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def run(shard, n, out):
    import torch
    torch.set_num_threads(1)
    import common as C
    import measure as M
    ctx = M.Ctx(argparse.Namespace(threads=1, max_eps=0))
    env = C.make_env()
    g = np.linspace(-10, 10, 9)
    grid = np.array([(x, y) for x in g for y in g])
    R = {k: [] for k in ("ep", "s", "true", "model", "agent_err")}
    for ep in list(ctx.test_eps)[shard::n]:
        lat, st, ac = ctx.episode(ep)
        c = [s for s in range(10, len(st) - 25) if np.linalg.norm(st[s, :2] - st[s, 2:4]) <= 80]
        if not c:
            continue
        for s in np.random.default_rng([7, int(ep)]).choice(c, min(8, len(c)), replace=False):
            A = ac[s:s + 25]
            fin = np.array([C.sim_run(env, st[s], A + d / 100.0)[25] for d in grid])
            true = np.linalg.norm(fin[:, 2:4] - st[s, 2:4], axis=1)
            cand = np.stack([C.action_blocks(A + d / 100.0, 0, 5) for d in grid])
            k = len(grid)
            z = ctx.roll(np.repeat(lat[[s - 10, s - 5, s]][None], k, 0),
                         np.repeat(C.action_blocks(ac, s - 10, 2)[None], k, 0), cand)
            zb = ctx.block(lat[s][None])[0]
            R["ep"].append(ep); R["s"].append(s); R["true"].append(true)
            R["model"].append(np.linalg.norm(ctx.block(z[:, 7]) - zb, axis=1))
            R["agent_err"].append(np.linalg.norm(ctx.probe.read(z[:, 7])[:, :2] - fin[:, :2], axis=1))
    np.savez(f"{out}/p2full_{shard}.npz", grid=grid, **{k: np.array(v) for k, v in R.items()})


def score(out):
    F = [np.load(f) for f in sorted(glob.glob(f"{out}/p2full_*.npz"))]
    ep, T, P, ag = (np.concatenate([f[k] for f in F]) for k in ("ep", "true", "model", "agent_err"))
    grid = F[0]["grid"]
    I, J = np.triu_indices(len(grid), 1)
    near = np.linalg.norm(grid[I] - grid[J], axis=1) <= 10
    I, J = I[near], J[near]
    rows = []                                    # start, moving index, still index
    for a in range(len(T)):
        for x, y in ((I, J), (J, I)):
            k = (T[a, x] >= 20) & (T[a, y] < 2)
            rows += [(a, p, q) for p, q in zip(x[k], y[k])]
    r = np.array(rows)
    a, m, s = r.T
    w = 1.0 / np.bincount(a, minlength=len(T))[a]          # every start counts once
    pm, ps, tm = P[a, m], P[a, s], T[a, m]
    print("starts", len(T), "episodes", len(set(ep)), "| starts with a flip", len(set(a)),
          "episodes", len(set(ep[a])), "pairs", len(r))

    def ci(v):
        e = ep[a]; u = np.unique(e)
        A = np.array([(w * v)[e == q].sum() for q in u]); B = np.array([w[e == q].sum() for q in u])
        g = np.random.default_rng(0).integers(0, len(u), (1000, len(u)))
        lo, hi = np.percentile(A[g].sum(1) / B[g].sum(1), [2.5, 97.5])
        return f"{A.sum() / B.sum():.3f} [{lo:.3f}, {hi:.3f}]"
    print("both right, cut 10 px      ", ci((pm >= 10) & (ps < 10)))
    for c in (5, 15, 20, 25, 30):
        print(f"both right, cut {c:2d} px      ", ci((pm >= c) & (ps < c)))
    print("order right (no cut)       ", ci(pm > ps))
    print("contrast kept, median      ", round(float(np.median((pm - ps) / (tm - T[a, s]))), 3))
    print("contrast at least half true", ci((pm - ps) >= 0.5 * (tm - T[a, s])))
    print("agent error median px      ", round(float(np.median(ag)), 2))
    from sklearn.metrics import roc_auc_score
    ok = (T >= 20) | (T < 2)
    print("AUROC moving vs still, all offsets", round(roc_auc_score(T[ok] >= 20, P[ok]), 3))
    has = np.zeros(len(T), bool); has[a] = True
    for nm, k in (("starts with a flip", has), ("starts without", ~has)):
        e = np.abs(P[k] - T[k])
        print(nm, k.sum(), "abs displacement error mean/median px", e.mean().round(2), np.median(e).round(2))
    st_only = (T < 2) & ~has[:, None]
    print("false motion >=10 px, still offsets: flip starts", (P[(T < 2) & has[:, None]] >= 10).mean().round(3),
          "| never-flip starts", (P[st_only] >= 10).mean().round(3))


def by_size(out):
    """Scores by size of the per-step offset. The offset adds up over 25 steps, so the end gap is far larger."""
    import common as C
    F = [np.load(f) for f in sorted(glob.glob(f"{out}/p2full_*.npz"))]
    ep, S, T, P = (np.concatenate([f[k] for f in F]) for k in ("ep", "s", "true", "model"))
    grid = F[0]["grid"]; env = C.make_env(); tab = C.lance_table(); idx = C.episode_index(tab)
    I, J = np.where(~np.eye(len(grid), dtype=bool))
    D = np.linalg.norm(grid[I] - grid[J], axis=1)
    g = np.random.default_rng(0)
    for lo, hi in ((0, 2.6), (2.6, 5.1), (5.1, 7.6), (7.6, 10.1)):
        k = (D > lo) & (D <= hi); recs = []; gap = []
        for a in range(len(T)):
            q = np.flatnonzero(k & (T[a, I] >= 20) & (T[a, J] < 2))
            if not len(q):
                continue
            pm, ps = P[a, I[q]], P[a, J[q]]
            recs.append((ep[a], (pm > ps).mean(), ((pm >= 10) & (ps < 10)).mean(), ((pm >= 20) & (ps < 20)).mean(),
                         ((pm - ps) >= .5 * (T[a, I[q]] - T[a, J[q]])).mean(), len(q)))
            if len(gap) < 80:
                st, ac = C.episode_arrays(tab, idx, ep[a]); s = S[a]; b = g.choice(q)
                e = [C.sim_run(env, st[s], ac[s:s + 25] + grid[x[b]] / 100.0)[25, :2] for x in (I, J)]
                gap.append(np.linalg.norm(e[0] - e[1]))
        R = np.array(recs); u = np.unique(R[:, 0]); at = [np.flatnonzero(R[:, 0] == e) for e in u]
        B = np.array([R[np.concatenate([at[i] for i in g.integers(0, len(u), len(u))])].mean(0) for _ in range(1000)])
        print(f"offset ({lo}, {hi}] px per step, end gap median {np.median(gap):.0f} px, starts {len(R)}, "
              f"episodes {len(u)}, pairs {int(R[:, 5].sum())}")
        for c, nm in ((1, "order right"), (2, "both right, cut 10"), (3, "both right, cut 20"), (4, "half contrast")):
            print(f"   {nm:20s} {R[:, c].mean():.3f} [{np.percentile(B[:, c], 2.5):.3f}, {np.percentile(B[:, c], 97.5):.3f}]")


def controls(out):
    """Smallest offsets, one random pair per start: readout ceiling, and the simulator started from the state the
    probe reads in the context latent (is the deciding information in the latent at all?)."""
    import common as C
    import measure as M
    ctx = M.Ctx(argparse.Namespace(threads=4, max_eps=0)); env = C.make_env()
    F = [np.load(f) for f in sorted(glob.glob(f"{out}/p2full_*.npz"))]
    ep, S, T, P = (np.concatenate([f[k] for f in F]) for k in ("ep", "s", "true", "model"))
    grid = F[0]["grid"]; g = np.random.default_rng(1)
    I, J = np.where((lambda d: (d > 0) & (d <= 2.6))(np.linalg.norm(grid[:, None] - grid[None], axis=-1)))
    ids, V = [], []
    for a in range(len(T)):
        q = np.flatnonzero((T[a, I] >= 20) & (T[a, J] < 2))
        if not len(q):
            continue
        b = g.choice(q); lat, st, ac = ctx.episode(ep[a]); s = S[a]; A = ac[s:s + 25]
        r = ctx.probe.read(lat[s][None])[0]
        sp = np.array([r[0], r[1], r[2], r[3], np.arctan2(r[5], r[4]), 0., 0.])
        sv = np.r_[sp[:5], st[s, 5:7]]                              # probe pose with the true velocity
        row = []
        for x in (I[b], J[b]):
            Ax = A + grid[x] / 100.0
            f = C.sim_run(env, st[s], Ax)[25]
            c = np.linalg.norm(ctx.block(ctx.render_enc(env, [f]))[0] - r[2:4])
            w = [np.linalg.norm(C.sim_run(env, z, Ax)[25, 2:4] - z[2:4]) for z in (sp, sv)]
            row.append([T[a, x], P[a, x], c, *w])
        ids.append(ep[a]); V.append(row)
    ids = np.array(ids); V = np.array(V); u = np.unique(ids); at = [np.flatnonzero(ids == e) for e in u]
    ix = [np.concatenate([at[i] for i in g.integers(0, len(u), len(u))]) for _ in range(1000)]
    print("pairs", len(V), "episodes", len(u))
    for k, nm in ((1, "model"), (2, "readout ceiling"), (3, "simulator, probe pose"), (4, "simulator, probe pose + true velocity")):
        m, s = V[:, 0, k], V[:, 1, k]; print(nm)
        for lab, v in (("order right", m > s), ("both right, cut 10", (m >= 10) & (s < 10)), ("both right, cut 20", (m >= 20) & (s < 20)),
                       ("half contrast", (m - s) >= .5 * (V[:, 0, 0] - V[:, 1, 0]))):
            lo, hi = np.percentile([v[i].mean() for i in ix], [2.5, 97.5]); print(f"   {lab:20s} {v.mean():.3f} [{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif sys.argv[1] == "size":
        by_size(sys.argv[2])
    elif sys.argv[1] == "controls":
        controls(sys.argv[2])
    else:
        score(sys.argv[2])
