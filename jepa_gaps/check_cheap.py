"""Cheap-fix tests. Does a trivial remedy already close the gap found in P3 and P4?

  p4: replace a hidden context frame by the model's own prediction of it. "known" is told which
      frames are hidden; "detected" replaces a frame when its one-step surprise exceeds the 99th
      percentile of surprise on clean frames of the probe-training episodes.
  p3: ordinary supervised error predictors, fitted on the probe-training episodes.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import measure as M  # noqa: E402


def boot(ep, f, n=500):
    u = np.unique(ep); idx = {e: np.flatnonzero(ep == e) for e in u}; g = np.random.default_rng(0)
    v = [f(np.concatenate([idx[e] for e in g.choice(u, len(u))])) for _ in range(n)]
    return np.percentile(v, [2.5, 97.5]).round(3)


def p4(ctx):
    env = C.make_env()

    def step(c, ac, t):                      # c: latents of frames t-15, t-10, t-5 -> predicted frame t
        a = C.action_blocks(ac, t - 15, 3)
        return ctx.roll(np.asarray(c)[None], a[None, :2], a[None, 2:])[0][3]
    clean = []
    for ep in ctx.probe_eps[:60]:
        lat, st, ac = ctx.episode(ep)
        ss = np.arange(15, len(st) - 1, 3)
        if len(ss):
            c, p, cand = ctx.inputs(lat, ac, ss - 5, 1)
            clean.append(((ctx.roll(c, p, cand)[:, 3] - lat[ss]) ** 2).mean(1))
    thr = np.quantile(np.concatenate(clean), 0.99)
    rows = []; hit = []; false = []
    for ep, s in M.sample_starts(ctx, 5, per_ep=10, seed=2):
        if s < 25:
            continue
        lat, st, ac = ctx.episode(ep)
        _, p, cand = ctx.inputs(lat, ac, np.array([s]), 5)
        for n, hid in ((1, [s]), (2, [s - 5, s]), (0, [])):
            seen = {t: lat[t] for t in range(s - 25, s + 1, 5)}
            for t in hid:
                seen[t] = ctx.render_enc(env, [st[t]], look={"block": M.WHITE})[0]
            kn, de = dict(seen), dict(seen)
            for t in (s - 10, s - 5, s):
                prev = [t - 15, t - 10, t - 5]
                if t in hid:
                    kn[t] = step([kn[q] for q in prev], ac, t)
                pr = step([de[q] for q in prev], ac, t)
                flag = ((pr - seen[t]) ** 2).mean() > thr
                (hit if t in hid else false).append(flag)
                if flag:
                    de[t] = pr
            e = []
            for d in ({t: lat[t] for t in seen}, seen, kn, de):
                z = ctx.roll(np.stack([d[t] for t in (s - 10, s - 5, s)])[None], p, cand)[0]
                e += [np.linalg.norm(ctx.block(z[[3, 7]]) - st[[s + 5, s + 25], 2:4], axis=1)]
            rows.append((ep, n, np.array(e)))
    print("P4 surprise threshold", thr, "| hidden frames flagged", np.mean(hit).round(3),
          "| visible frames flagged", np.mean(false).round(3))
    for n in (0, 1, 2):
        ep = np.array([r[0] for r in rows if r[1] == n]); E = np.stack([r[2] for r in rows if r[1] == n])
        for h, nm in ((0, "h=1"), (1, "h=5")):
            print(f"hidden {n} {nm} n={len(ep)} mean px:", dict(zip(
                ("visible", "as is", "known", "detected"), E[:, :, h].mean(0).round(2).tolist())),
                "detected 95%", boot(ep, lambda i: E[i, 3, h].mean()))


def p3(ctx):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def feats(eps):
        X, G, E, ID = [], [], [], []
        for ep in eps:
            lat, st, ac = ctx.episode(ep)
            ss = np.arange(10, len(st) - 25, 2)
            if not len(ss):
                continue
            c, p, cand = ctx.inputs(lat, ac, ss, 5)
            z = ctx.roll(c, p, cand)
            r = ctx.probe.read(z.reshape(-1, z.shape[-1])).reshape(len(ss), -1)
            X.append(np.concatenate([c[:, 2], z[:, 7], cand.reshape(len(ss), -1), r], 1))
            G.append(np.concatenate([r, cand.reshape(len(ss), -1)], 1))
            E.append(np.linalg.norm(ctx.block(z[:, 7]) - st[ss + 25, 2:4], axis=1)); ID.append(np.full(len(ss), ep))
        return [np.concatenate(v) for v in (X, G, E, ID)]
    Xa, Ga, Ea, _ = feats(ctx.probe_eps); Xb, Gb, Eb, ib = feats(ctx.test_eps)
    ya, yb = Ea >= np.quantile(Ea, .8), Eb >= np.quantile(Eb, .8)
    print("P3 train/test rollouts", len(ya), len(yb), "failure cut px", np.quantile(Eb, .8).round(2))
    for nm, m, a, b in (
        ("boosted trees on read-out positions + actions", HistGradientBoostingClassifier(random_state=0), Ga, Gb),
        ("small network on latents + actions + positions", make_pipeline(StandardScaler(), MLPClassifier(
            (128,), alpha=1.0, early_stopping=True, random_state=0)), Xa, Xb)):
        q = m.fit(a, ya).predict_proba(b)[:, 1]
        print(f"{nm}: AUROC {roc_auc_score(yb, q):.3f}", boot(ib, lambda i: roc_auc_score(yb[i], q[i]), 200))


if __name__ == "__main__":
    {"p3": p3, "p4": p4}[sys.argv[1]](M.Ctx(argparse.Namespace(threads=2, max_eps=0)))
