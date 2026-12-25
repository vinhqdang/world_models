"""Kill test for P2 (fixed in PLAN_kill_p2.md). Subcommands:
  split                 episode split (seed 11) and ordinary starts -> OUT/kill/split.json
  verify                render-vs-cache check (5 cached episodes); untouched model on the old controls via this code path
  data SHARD N [MAX]    latents for train/val (sets N and R) and test pairs; resumable chunks in OUT/kill/data
  data2 SHARD N [MAX]   second near-contact start per training episode (set N2) -> OUT/kill/data/n2_*.npz
  train NAME            NAME in F1 F2 F3 F3q F3d D: lr from {5e-5, 2e-4}, epoch by validation loss -> OUT/kill/NAME.pt
  score                 test pairs and ordinary 5-step errors, once -> OUT/kill/results.json, OUT/kill/test_pairs.npz
  score2                M, F3, F3d on the stored test pairs -> OUT/kill/results2.json, OUT/kill/test_pairs2.npz
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import common as C  # noqa: E402

K = C.OUT / "kill"
DATA = K / "data"
G = np.array([(x, y) for x in np.linspace(-10, 10, 9) for y in np.linspace(-10, 10, 9)])  # 81 offsets, px
CHUNK = 20
LRS = (5e-5, 2e-4)
EPOCHS = {"F1": 60, "F2": 30, "F3": 30, "F3q": 30, "F3d": 30, "D": 60}
PATIENCE = 5  # fine-tunes stop after 5 epochs without a better validation loss (added to the plan before training)
TV_KEYS = ["split", "set", "ep", "s", "flip", "off", "past", "cand", "ctx", "fut", "disp"]


def load_ctx(threads):
    import measure as M
    return M.Ctx(argparse.Namespace(threads=threads, max_eps=0, per_ep=0))


def load_split():
    return json.loads((K / "split.json").read_text())


def norm2(x):
    return np.linalg.norm(x, axis=-1)


# ----------------------------------------------------------------------------- split
def cmd_split(_):
    K.mkdir(parents=True, exist_ok=True)
    pe, oldt = C.split_episodes(0)
    old = sorted(set(pe) | set(oldt))
    assert len(old) == 550
    idx = C.episode_index(C.lance_table())
    oldset = set(old)
    rest = np.array([e for e in sorted(idx) if e not in oldset])
    perm = np.random.default_rng(11).permutation(rest)
    test, train, val = (sorted(int(e) for e in x) for x in (perm[:300], perm[300:4300], perm[4300:4700]))
    sets = {"test": set(test), "train": set(train), "val": set(val), "old": oldset}
    names = list(sets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not (sets[names[i]] & sets[names[j]]), (names[i], names[j])
    cand = [(e, s) for e in test for s in range(10, idx[e][1] - 25)]
    pick = np.random.default_rng(11).choice(len(cand), 1500, replace=False)
    ordinary = [[int(cand[i][0]), int(cand[i][1])] for i in sorted(pick)]
    out = dict(test=test, train=train, val=val, old=old, train_q=train[:1000], ordinary=ordinary)
    (K / "split.json").write_text(json.dumps(out))
    print({k: len(v) for k, v in out.items()}, "disjoint: ok", flush=True)


# ----------------------------------------------------------------------------- data generation
def make_pair(ctx, env, st, ac, s, offs):
    """Test-pair record: rendered context at s-10, s-5, s; rendered sim finals of the two members (ceiling)."""
    A = ac[s:s + 25]
    fins = [C.sim_run(env, st[s], A + o / 100.0)[25] for o in offs]
    lat = ctx.render_enc(env, np.vstack([st[[s - 10, s - 5, s]], np.stack(fins)]))
    return dict(ctx=lat[:3], ceil=lat[3:], past=C.action_blocks(ac, s - 10, 2),
                cand=np.stack([C.action_blocks(A + o / 100.0, 0, 5) for o in offs]),
                act=A, off=np.stack(offs), disp=np.array([norm2(f[2:4] - st[s, 2:4]) for f in fins]))


def near_specs(ctx, env, st, ac, s, rng):
    """Set N at start s: 12 random offsets simulated, keep 4 branches (closest flip pair + random). Draws from rng after s."""
    A = ac[s:s + 25]
    offs = [int(k) for k in rng.choice(81, 12, replace=False)]
    fin = {k: C.sim_run(env, st[s], A + G[k] / 100.0) for k in offs}
    d = {k: norm2(fin[k][25, 2:4] - st[s, 2:4]) for k in offs}
    flips = [(i, j) for i in offs for j in offs if i != j and d[i] >= 20 and d[j] < 2]
    if flips:
        i, j = min(flips, key=lambda p: norm2(G[p[0]] - G[p[1]]))
        keep = [i, j] + [int(k) for k in rng.choice([k for k in offs if k not in (i, j)], 2, replace=False)]
    else:
        i = j = -1
        keep = [int(k) for k in rng.choice(offs, 4, replace=False)]
    return [dict(set=0, s=s, off=G[k], flip=int(k in (i, j)), past=C.action_blocks(ac, s - 10, 2),
                 cand=C.action_blocks(A + G[k] / 100.0, 0, 5), fut=fin[k][[5, 10, 15, 20, 25]],
                 disp=fin[k][25, 2:4] - st[s, 2:4]) for k in keep]


def render_rows(ctx, env, ep, starts, code):
    """starts: list of (context states (3,7), specs). Renders contexts and futures, returns one row dict per spec."""
    ctx_lat = ctx.render_enc(env, np.concatenate([c for c, _ in starts]))
    fut_lat = ctx.render_enc(env, np.concatenate([sp["fut"] for _, sps in starts for sp in sps])).reshape(-1, 5, 192)
    rows, j = [], 0
    for a, (_, sps) in enumerate(starts):
        for sp in sps:
            rows.append(dict(split=code, set=sp["set"], ep=ep, s=sp["s"], flip=sp["flip"], off=sp["off"],
                             past=sp["past"], cand=sp["cand"], ctx=ctx_lat[3 * a:3 * a + 3], fut=fut_lat[j],
                             disp=sp["disp"]))
            j += 1
    return rows


def tv_episode(ctx, env, ep, code):
    st, ac = C.episode_arrays(ctx.tab, ctx.idx, ep)
    ac = ac.astype(np.float64)
    L = len(st)
    valid = np.arange(10, L - 25)
    rng = np.random.default_rng([11, ep])
    starts = []  # (context states (3,7), specs)
    near = valid[norm2(st[valid, :2] - st[valid, 2:4]) <= 80]
    if len(near):  # set N: one start
        s = int(rng.choice(near))
        starts.append((st[[s - 10, s - 5, s]], near_specs(ctx, env, st, ac, s, rng)))
    for s in (int(x) for x in rng.choice(valid, 4, replace=False)):  # set R: recorded actions and states
        spec = dict(set=1, s=s, off=np.zeros(2), flip=0, past=C.action_blocks(ac, s - 10, 2),
                    cand=C.action_blocks(ac, s, 5), fut=st[s + 5 * np.arange(1, 6)], disp=st[s + 25, 2:4] - st[s, 2:4])
        starts.append((st[[s - 10, s - 5, s]], [spec]))
    return render_rows(ctx, env, ep, starts, code)


def n2_episode(ctx, env, ep):
    """Second set N start of a training episode: a near-contact start other than the first one tv_episode uses."""
    st, ac = C.episode_arrays(ctx.tab, ctx.idx, ep)
    ac = ac.astype(np.float64)
    valid = np.arange(10, len(st) - 25)
    near = valid[norm2(st[valid, :2] - st[valid, 2:4]) <= 80]
    if not len(near):
        return []
    s1 = int(np.random.default_rng([11, ep]).choice(near))  # the start tv_episode draws first
    rng = np.random.default_rng([11, ep, 2])
    candidates = near[near != s1]
    if not len(candidates):
        return []
    s = int(rng.choice(candidates))
    return render_rows(ctx, env, ep, [(st[[s - 10, s - 5, s]], near_specs(ctx, env, st, ac, s, rng))], 0)


def test_episode(ctx, env, ep, ords):
    st, ac = C.episode_arrays(ctx.tab, ctx.idx, ep)
    ac = ac.astype(np.float64)
    valid = np.arange(10, len(st) - 25)
    near = valid[norm2(st[valid, :2] - st[valid, 2:4]) <= 80]
    rng = np.random.default_rng([11, ep, 1])
    pick = rng.choice(near, min(8, len(near)), replace=False) if len(near) else []
    Dm = norm2(G[:, None] - G[None])
    ok = (Dm > 0) & (Dm <= 2.6)
    pairs, sampled = [], 0
    for s in sorted(int(x) for x in pick):
        sampled += 1
        A = ac[s:s + 25]
        fin = np.stack([C.sim_run(env, st[s], A + G[k] / 100.0)[25] for k in range(81)])
        disp = norm2(fin[:, 2:4] - st[s, 2:4])
        pr = np.argwhere(ok & (disp[:, None] >= 20) & (disp[None, :] < 2))  # (moving, still) ordered pairs
        if not len(pr):
            continue
        i, j = pr[rng.integers(len(pr))]
        pairs.append(make_pair(ctx, env, st, ac, s, [G[i], G[j]]) | dict(ep=ep, s=s))
    ordrows = []
    for e, s in ords:
        ordrows.append(dict(ep=e, s=s, ctx=ctx.render_enc(env, st[[s - 10, s - 5, s]]),
                            past=C.action_blocks(ac, s - 10, 2), cand=C.action_blocks(ac, s, 5), truth=st[s + 25, 2:4]))
    return pairs, sampled, ordrows


def stack_pairs(pairs):
    f = np.float32
    return dict(ep=np.array([p["ep"] for p in pairs], int), s=np.array([p["s"] for p in pairs], int),
                ctx=np.asarray([p["ctx"] for p in pairs], f).reshape(-1, 3, 192),
                past=np.asarray([p["past"] for p in pairs], f).reshape(-1, 2, 10),
                cand=np.asarray([p["cand"] for p in pairs], f).reshape(-1, 2, 5, 10),
                ceil=np.asarray([p["ceil"] for p in pairs], f).reshape(-1, 2, 192),
                act=np.asarray([p["act"] for p in pairs], f).reshape(-1, 25, 2),
                off=np.asarray([p["off"] for p in pairs], f).reshape(-1, 2, 2),
                disp=np.asarray([p["disp"] for p in pairs], f).reshape(-1, 2))


def cmd_data(args):
    shard, n = int(args[0]), int(args[1])
    maxc = int(args[2]) if len(args) > 2 else 10 ** 9
    sp = load_split()
    ctx = load_ctx(1)
    env = C.make_env()
    DATA.mkdir(parents=True, exist_ok=True)
    tv = [(0, e) for e in sp["train"][shard::n]] + [(1, e) for e in sp["val"][shard::n]]
    te = sp["test"][shard::n]
    ordmap = {}
    for e, s in sp["ordinary"]:
        ordmap.setdefault(e, []).append((e, s))
    done = 0
    for kk in range(0, len(tv), CHUNK):
        path = DATA / f"tv_{shard}_{kk // CHUNK:03d}.npz"
        if path.exists() or done >= maxc:
            continue
        t0 = time.time()
        rows = [r for code, e in tv[kk:kk + CHUNK] for r in tv_episode(ctx, env, e, code)]
        np.savez(path, **{k: np.asarray([r[k] for r in rows]) for k in TV_KEYS})
        print(path.name, len(rows), f"{time.time() - t0:.1f}s", flush=True)
        done += 1
    for kk in range(0, len(te), CHUNK):
        path = DATA / f"te_{shard}_{kk // CHUNK:03d}.npz"
        if path.exists() or done >= maxc:
            continue
        t0 = time.time()
        pairs, ords, cnt = [], [], []
        for e in te[kk:kk + CHUNK]:
            pr, nst, orr = test_episode(ctx, env, e, ordmap.get(e, []))
            pairs += pr
            ords += orr
            cnt.append((e, nst, len(pr)))
        P = stack_pairs(pairs) if pairs else {}
        O = dict(o_ep=np.array([o["ep"] for o in ords], int), o_s=np.array([o["s"] for o in ords], int),
                 o_ctx=np.asarray([o["ctx"] for o in ords], np.float32).reshape(-1, 3, 192),
                 o_past=np.asarray([o["past"] for o in ords], np.float32).reshape(-1, 2, 10),
                 o_cand=np.asarray([o["cand"] for o in ords], np.float32).reshape(-1, 5, 10),
                 o_truth=np.asarray([o["truth"] for o in ords], np.float32).reshape(-1, 2))
        PP = {"p_" + k: v for k, v in P.items()}
        np.savez(path, e_ep=np.array(cnt, int).reshape(-1, 3)[:, 0], e_sampled=np.array(cnt, int).reshape(-1, 3)[:, 1],
                 e_pairs=np.array(cnt, int).reshape(-1, 3)[:, 2], **PP, **O)
        print(path.name, len(pairs), "pairs", f"{time.time() - t0:.1f}s", flush=True)
        done += 1


def cmd_data2(args):
    shard, n = int(args[0]), int(args[1])
    maxc = int(args[2]) if len(args) > 2 else 10 ** 9
    sp = load_split()
    ctx = load_ctx(1)
    env = C.make_env()
    DATA.mkdir(parents=True, exist_ok=True)
    tr = sp["train"][shard::n]
    done = 0
    for kk in range(0, len(tr), CHUNK):
        path = DATA / f"n2_{shard}_{kk // CHUNK:03d}.npz"
        if path.exists() or done >= maxc:
            continue
        t0 = time.time()
        rows = [r for e in tr[kk:kk + CHUNK] for r in n2_episode(ctx, env, e)]
        if not rows:  # not expected; nothing is saved for an empty chunk
            print(path.name, "no rows", flush=True)
            continue
        np.savez(path, **{k: np.asarray([r[k] for r in rows]) for k in TV_KEYS})
        print(path.name, len(rows), f"{time.time() - t0:.1f}s", flush=True)
        done += 1


# ----------------------------------------------------------------------------- verification
def cmd_verify(_):
    ctx = load_ctx(4)
    env = C.make_env()
    eps5 = C.split_episodes(0)[1][:5]
    stats = []
    for e in eps5:
        st, _ = C.episode_arrays(ctx.tab, ctx.idx, e)
        cache = C.load_latents(e)
        rend = ctx.render_enc(env, st)
        cos = (rend * cache).sum(1) / (norm2(rend) * norm2(cache))
        stats.append(dict(ep=int(e), frames=len(st),
                          rel_mse=float(((rend - cache) ** 2).sum() / (cache ** 2).sum()),
                          cos_median=float(np.median(cos)),
                          probe_err_cache_px=float(np.median(norm2(ctx.block(cache) - st[:, 2:4]))),
                          probe_err_render_px=float(np.median(norm2(ctx.block(rend) - st[:, 2:4])))))
    print("cache vs render", json.dumps(stats, indent=1), flush=True)
    # untouched model on the old controls, through the new code path (rendered context, same starts and pairs)
    F = [np.load(f) for f in sorted(glob.glob(str(C.OUT / "p2full_*.npz")))]
    ep, S, T = (np.concatenate([f[k] for f in F]) for k in ("ep", "s", "true"))
    g = np.random.default_rng(1)
    Dm = norm2(G[:, None] - G[None])
    I, J = np.where((Dm > 0) & (Dm <= 2.6))
    pairs, maxdiff = [], 0.0
    for a in range(len(T)):
        q = np.flatnonzero((T[a, I] >= 20) & (T[a, J] < 2))
        if not len(q):
            continue
        b = g.choice(q)
        st, ac = C.episode_arrays(ctx.tab, ctx.idx, int(ep[a]))
        ac = ac.astype(np.float64)
        p = make_pair(ctx, env, st, ac, int(S[a]), [G[I[b]], G[J[b]]])
        maxdiff = max(maxdiff, float(np.abs(p["disp"] - T[a, [I[b], J[b]]]).max()))
        pairs.append(p | dict(ep=int(ep[a]), s=int(S[a])))
    P = stack_pairs(pairs)
    out = evaluate(ctx, env, P, {"M": official_fn(ctx.model)})
    print("pairs", len(P["ep"]), "episodes", len(set(P["ep"])), "max |sim truth - stored truth| px", round(maxdiff, 4))
    print_table(P, out, ["M"], with_ceil_sim=True)


# ----------------------------------------------------------------------------- shared evaluation
def official_fn(model):
    def f(c, p, a):
        with torch.no_grad():
            r = C.rollout(model, torch.from_numpy(np.ascontiguousarray(c)), torch.from_numpy(np.ascontiguousarray(p)),
                          torch.from_numpy(np.ascontiguousarray(a)))
        return r.numpy()[:, 3:]
    return f


def sim_disp(env, P, pose):
    out = np.zeros((len(pose), 2))
    for n in range(len(pose)):
        r = pose[n]
        sp = np.array([r[0], r[1], r[2], r[3], np.arctan2(r[5], r[4]), 0.0, 0.0])
        for m in (0, 1):
            tr = C.sim_run(env, sp, P["act"][n] + P["off"][n, m] / 100.0)
            out[n, m] = norm2(tr[25, 2:4] - sp[2:4])
    return out


def evaluate(ctx, env, P, fns):
    """Displacement (px) of the block over the 25 steps for the moving member (col 0) and the still member (col 1)."""
    z0 = ctx.block(P["ctx"][:, 2])
    out = {}
    for name, fn in fns.items():
        out[name] = np.stack([norm2(ctx.block(fn(P["ctx"], P["past"], P["cand"][:, m])[:, 4]) - z0) for m in (0, 1)], 1)
    out["ceil"] = np.stack([norm2(ctx.block(P["ceil"][:, m]) - z0) for m in (0, 1)], 1)
    out["S"] = sim_disp(env, P, ctx.probe.read(P["ctx"][:, 2]))
    return out


def share_ci(ep, ind):
    return C.boot_fn(ep, [ind.astype(float)], lambda m: m[0])


def print_table(P, out, names, with_ceil_sim=False):
    tm, ts = P["disp"][:, 0], P["disp"][:, 1]
    ep = P["ep"]
    rows = {}
    for name in names + (["ceil", "S"] if with_ceil_sim else []):
        pm, ps = out[name][:, 0], out[name][:, 1]
        rows[name] = dict(order=share_ci(ep, pm > ps), both10=share_ci(ep, (pm >= 10) & (ps < 10)),
                          both20=share_ci(ep, (pm >= 20) & (ps < 20)),
                          half=share_ci(ep, (pm - ps) >= 0.5 * (tm - ts)))
    for name, r in rows.items():
        print(name, {k: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]" for k, v in r.items()}, flush=True)
    return rows


def ft32(x):
    return torch.as_tensor(np.asarray(x, dtype=np.float32))


# ----------------------------------------------------------------------------- networks
def roll_grad(model, ctx, act_past, act_cand, H=3):
    """Same operations as common.rollout (differentiable). Returns (B, H+T, D)."""
    all_act = model.action_encoder(torch.cat([act_past, act_cand], dim=1))
    emb = [ctx[:, k] for k in range(H)]
    for t in range(act_cand.shape[1]):
        lo = max(0, H + t - 3)
        e = torch.stack(emb[lo:], dim=1)
        a = all_act[:, lo:H + t]
        emb.append(model.predict(e, a)[:, -1])
    return torch.stack(emb, dim=1)


class F1Net(torch.nn.Module):
    """Residual MLP: last three latents and their three action blocks -> next latent (from scratch)."""

    def __init__(self, mu, sd, h=512):
        super().__init__()
        self.register_buffer("mu", torch.as_tensor(mu))
        self.register_buffer("sd", torch.as_tensor(sd))
        self.inp = torch.nn.Linear(3 * 192 + 3 * 10, h)
        self.res = torch.nn.Sequential(torch.nn.GELU(), torch.nn.Linear(h, h), torch.nn.GELU(), torch.nn.Linear(h, h))
        self.out = torch.nn.Linear(h, 192)

    def step(self, win, blk):
        x = torch.cat([((win - self.mu) / self.sd).flatten(1), blk.flatten(1)], 1)
        h = self.inp(x)
        h = h + self.res(h)
        return win[:, -1] + self.out(h)


def roll_mlp(net, c, p, a):
    seq = list(c.unbind(1))
    blk = torch.cat([p, a], 1)
    out = []
    for k in range(3, 8):
        nxt = net.step(torch.stack(seq[k - 3:k], 1), blk[:, k - 3:k])
        seq.append(nxt)
        out.append(nxt)
    return torch.stack(out, 1)


class DNet(torch.nn.Module):
    """Diagnostic: (probe pose, actions) -> final block displacement vector (px), trained with state labels."""

    def __init__(self, xm, xs, h=256):
        super().__init__()
        self.register_buffer("xm", torch.as_tensor(xm))
        self.register_buffer("xs", torch.as_tensor(xs))
        self.net = torch.nn.Sequential(torch.nn.Linear(6 + 70, h), torch.nn.GELU(), torch.nn.Linear(h, h),
                                       torch.nn.GELU(), torch.nn.Linear(h, 2))

    def forward(self, pose, past, cand):
        x = torch.cat([pose, past.flatten(1), cand.flatten(1)], 1)
        return self.net((x - self.xm) / self.xs) * 10.0


def load_model(name, ctx):
    """Official model (M), or a saved fix (F1 network, or fine-tuned LeWM)."""
    if name == "M":
        return ctx.model
    if name == "F1":
        sd = torch.load(K / "F1.pt", weights_only=True)
        net = F1Net(np.zeros(192, np.float32), np.ones(192, np.float32))
        net.load_state_dict(sd)
        return net.eval()
    m = C.build_lewm()
    m.load_state_dict(torch.load(K / f"{name}.pt", weights_only=True))
    return m.eval()


def fn_of(name, model):
    if name == "F1":
        return lambda c, p, a: roll_mlp(model, torch.from_numpy(c), torch.from_numpy(p), torch.from_numpy(a)).detach().numpy()
    return official_fn(model)


# ----------------------------------------------------------------------------- training
def load_npz(pattern):
    parts = []
    for f in sorted(glob.glob(str(DATA / pattern))):
        with np.load(f) as z:
            if len(z["split"]):
                parts.append({k: z[k] for k in TV_KEYS})
    return parts


def load_tv(n2=False):
    parts = load_npz("tv_*.npz")
    if n2:  # F3d only: second near-contact starts, training episodes, split 0 (validation unchanged)
        extra = load_npz("n2_*.npz")
        assert extra, "F3d: no n2 files in DATA"
        assert all((p["split"] == 0).all() for p in extra), "n2 rows must have split 0"
        nep = np.concatenate([p["ep"] for p in extra]).tolist()
        ns = np.concatenate([p["s"] for p in extra]).tolist()
        assert set(nep) <= set(load_split()["train"]), "n2 episode outside the training split"
        base_ep = np.concatenate([p["ep"] for p in parts])
        base_s = np.concatenate([p["s"] for p in parts])
        base_set = np.concatenate([p["set"] for p in parts])
        setN = set(zip(base_ep[base_set == 0].tolist(), base_s[base_set == 0].tolist()))
        assert not (set(zip(nep, ns)) & setN), "n2 (ep, s) overlaps set N"
        print(f"n2 rows {len(nep)} from {len(set(nep))} episodes", flush=True)
        parts += extra
    return {k: np.concatenate([p[k] for p in parts]) for k in TV_KEYS}


def bn_eval(net):
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm1d):
            m.eval()


def loss_of(name, net, b):
    c, p, a, f, d, pose = b
    if name == "F1":
        return ((roll_mlp(net, c, p, a) - f) ** 2).mean()
    if name == "D":
        return ((net(pose, p, a) - d) ** 2).mean()
    return ((roll_grad(net, c, p, a)[:, 3:] - f) ** 2).mean()


def cmd_train(args):
    name = args[0]
    ctx = load_ctx(4)
    torch.set_grad_enabled(True)  # common.set_threads disables gradients; training needs them
    D = load_tv(name == "F3d")
    sp = load_split()
    tr = np.flatnonzero(D["split"] == 0)
    va = np.flatnonzero(D["split"] == 1)
    if name == "F2":
        tr = tr[D["set"][tr] == 1]
    if name == "F3q":
        tr = tr[np.isin(D["ep"][tr], sp["train_q"])]
    pose_all = ctx.probe.read(D["ctx"][:, 2]).astype(np.float32)
    B = {k: (ft32(D[k]) if k in ("ctx", "past", "fut", "disp") else None) for k in ("ctx", "past", "fut", "disp")}
    cand = ft32(D["cand"])
    pose = ft32(pose_all)

    def pack(ix):
        ix = torch.as_tensor(ix)
        return (B["ctx"][ix], B["past"][ix], cand[ix], B["fut"][ix], B["disp"][ix], pose[ix])
    print(f"{name}: train rows {len(tr)} (N {int((D['set'][tr] == 0).sum())}, R {int((D['set'][tr] == 1).sum())}), "
          f"val rows {len(va)}", flush=True)
    if name == "F1":
        mu = D["ctx"][tr].reshape(-1, 192).mean(0)
        sdv = D["ctx"][tr].reshape(-1, 192).std(0) + 1e-6

        def make():
            n = F1Net(mu, sdv)
            return n, list(n.parameters())
    elif name == "D":
        x = torch.cat([pose[tr], B["past"][tr].flatten(1), cand[tr].flatten(1)], 1)

        def make():
            n = DNet(x.mean(0).numpy(), x.std(0).numpy() + 1e-6)
            return n, list(n.parameters())
    else:
        def make():
            m = C.build_lewm()
            for mod in (m.encoder, m.projector):
                mod.requires_grad_(False)
            # assert: differentiable rollout equals common.rollout exactly (official weights, eval mode)
            m.eval()
            ix = torch.as_tensor(va[:64])
            c, p, a = B["ctx"][ix], B["past"][ix], cand[ix]
            with torch.no_grad():
                ref = C.rollout(m, c, p, a)
            got = roll_grad(m, c, p, a)
            assert torch.equal(ref, got), "differentiable rollout differs from common.rollout"
            print("assert ok: differentiable rollout == common.rollout", flush=True)
            return m, [q for mod in (m.action_encoder, m.predictor, m.pred_proj) for q in mod.parameters()]
    Ttr = pack(tr)
    Tva = pack(va)
    runs = {}
    for lr in LRS:
        torch.manual_seed(0)
        net, params = make()
        opt = torch.optim.Adam(params, lr=lr)
        rng = np.random.default_rng(0)
        hist, best = [], (np.inf, None, -1)
        t0 = time.time()
        part, first = K / f"{name}_{lr:g}.part", 0
        if part.exists():  # resume an interrupted run exactly
            s = torch.load(part, weights_only=False)
            net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"])
            rng.bit_generator.state = s["np"]; torch.set_rng_state(s["torch"])
            hist, best, first = s["hist"], s["best"], s["epoch"] + 1
            print(f"{name} lr {lr:g} resumed at epoch {first}", flush=True)
        for e in range(first, EPOCHS[name]):
            if name.startswith(("F2", "F3")) and e - 1 - best[2] >= PATIENCE:
                print(f"{name} lr {lr:g} stopped early before epoch {e}", flush=True)
                break
            net.train()
            bn_eval(net)
            tl = []
            perm = rng.permutation(len(tr))
            for i in range(0, len(tr), 256):
                b = tuple(x[torch.as_tensor(perm[i:i + 256])] for x in Ttr)
                loss = loss_of(name, net, b)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tl.append(loss.item())
            net.eval()
            with torch.no_grad():
                vl = [loss_of(name, net, tuple(x[i:i + 4096] for x in Tva)).item() * len(Tva[0][i:i + 4096])
                      for i in range(0, len(va), 4096)]
                v = sum(vl) / len(va)
            hist.append((float(np.mean(tl)), float(v)))
            if v < best[0]:
                best = (float(v), {k: q.detach().clone() for k, q in net.state_dict().items()}, e)
            print(f"{name} lr {lr:g} epoch {e:2d} train {np.mean(tl):.5f} val {v:.5f} ({time.time() - t0:.0f}s)", flush=True)
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), np=rng.bit_generator.state,
                            torch=torch.get_rng_state(), hist=hist, best=best, epoch=e), K / "tmp.part")
            (K / "tmp.part").replace(part)
        runs[lr] = dict(best_val=best[0], best_epoch=best[2], hist=hist, state=best[1])
    chosen = min(LRS, key=lambda lr: runs[lr]["best_val"])
    torch.save(runs[chosen]["state"], K / f"{name}.pt")
    log = dict(name=name, train_rows=int(len(tr)), val_rows=int(len(va)), chosen_lr=chosen,
               chosen_epoch=runs[chosen]["best_epoch"], runs={str(lr): {k: v for k, v in runs[lr].items() if k != "state"}
                                                              for lr in LRS})
    (K / f"{name}_log.json").write_text(json.dumps(log, indent=1))
    print(f"{name} chosen lr {chosen:g} epoch {runs[chosen]['best_epoch']}", flush=True)


# ----------------------------------------------------------------------------- score (test, once)
def load_test():
    """Stored test pairs (P), ordinary starts (O) and episode counts (E), from DATA/te_*.npz."""
    sp = load_split()
    test_set, train_set, val_set, old = (set(sp[k]) for k in ("test", "train", "val", "old"))
    assert not (test_set & (train_set | val_set | old))
    files = sorted(glob.glob(str(DATA / "te_*.npz")))
    parts = [dict(np.load(f)) for f in files]

    def cat(key):
        return np.concatenate([q[key] for q in parts if key in q and len(q[key])])
    keys = sorted(set().union(*[set(q) for q in parts]))
    P = {k[2:]: cat(k) for k in keys if k.startswith("p_")}
    O = {k: cat(k) for k in keys if k.startswith("o_")}
    E = {k: cat(k) for k in ("e_ep", "e_sampled", "e_pairs")}
    assert set(P["ep"]) <= test_set and set(O["o_ep"]) <= test_set
    return P, O, E


def cmd_score(_):
    ctx = load_ctx(4)
    env = C.make_env()
    P, O, E = load_test()
    sampled, npairs = int(E["e_sampled"].sum()), int(E["e_pairs"].sum())
    names = ["M", "F1", "F2", "F3", "F3q"]
    fns = {n: fn_of(n, load_model(n, ctx)) for n in names}
    out = evaluate(ctx, env, P, fns)
    # D diagnostic: displacement vector length from (probe pose, actions)
    dn = DNet(np.zeros(76, np.float32), np.ones(76, np.float32))
    dn.load_state_dict(torch.load(K / "D.pt", weights_only=True))
    dn.eval()
    pose = ctx.probe.read(P["ctx"][:, 2]).astype(np.float32)
    with torch.no_grad():
        out["D"] = np.stack([norm2(dn(ft32(pose), ft32(P["past"]), ft32(P["cand"][:, m])).numpy()) for m in (0, 1)], 1)
    # ordinary 5-step block error on random test starts
    ordres = {}
    for n in names:
        pr = fns[n](O["o_ctx"], O["o_past"], O["o_cand"])[:, 4]
        ordres[n] = norm2(ctx.block(pr) - O["o_truth"])
    rows = print_table(P, out, names + ["D"], with_ceil_sim=True)
    ep, tm, ts = P["ep"], P["disp"][:, 0], P["disp"][:, 1]
    half = {n: (out[n][:, 0] - out[n][:, 1]) >= 0.5 * (tm - ts) for n in names + ["D", "ceil", "S"]}
    rr = {}
    for n in ["F1", "F2", "F3", "F3q", "D"]:
        if n not in half:
            continue
        rr[n] = C.boot_fn(ep, [half[n].astype(float), half["M"].astype(float), half["S"].astype(float)],
                          lambda m: (m[0] - m[1]) / (m[2] - m[1]))
    conf = C.boot_fn(ep, [half["M"].astype(float), half["S"].astype(float)], lambda m: m[1] - m[0])
    ordtab = {n: {"mean": float(ordres[n].mean()), "median": float(np.median(ordres[n]))} for n in names}
    res = dict(starts_sampled=sampled, starts_with_pair=npairs, pairs=int(len(ep)), episodes=int(len(set(ep))),
               confirmation_S_minus_M=conf, recovered_r={k: v for k, v in rr.items()},
               shares={n: rows[n] for n in rows}, ordinary_5step_px=ordtab,
               ordinary_starts=int(len(O["o_ep"])))
    (K / "results.json").write_text(json.dumps(res, indent=1, default=float))
    np.savez(K / "test_pairs.npz", true=P["disp"], M=out["M"], F1=out["F1"], F2=out["F2"], F3=out["F3"],
             F3q=out["F3q"], S=out["S"], ceiling=out["ceil"], D=out["D"], episode=P["ep"], start=P["s"],
             offset_moving=P["off"][:, 0], offset_still=P["off"][:, 1])
    print(json.dumps(res, indent=1, default=float), flush=True)


def cmd_score2(_):
    if not (K / "F3d.pt").exists():
        raise SystemExit("F3d.pt is missing: train F3d first")
    ctx = load_ctx(4)
    env = C.make_env()
    P, O, _ = load_test()
    names = ["M", "F3", "F3d"]
    fns = {n: fn_of(n, load_model(n, ctx)) for n in names}
    out = evaluate(ctx, env, P, fns)
    rows = print_table(P, out, names, with_ceil_sim=True)
    ep, tm, ts = P["ep"], P["disp"][:, 0], P["disp"][:, 1]
    half = {n: ((out[n][:, 0] - out[n][:, 1]) >= 0.5 * (tm - ts)).astype(float) for n in names + ["S"]}
    rr = {n: C.boot_fn(ep, [half[n], half["M"], half["S"]], lambda m: (m[0] - m[1]) / (m[2] - m[1])) for n in ["F3", "F3d"]}
    diff = C.boot_fn(ep, [half["F3d"], half["F3"], half["M"], half["S"]],
                     lambda m: (m[0] - m[2]) / (m[3] - m[2]) - (m[1] - m[2]) / (m[3] - m[2]))
    ordres = {n: norm2(ctx.block(fns[n](O["o_ctx"], O["o_past"], O["o_cand"])[:, 4]) - O["o_truth"]) for n in names}
    ordtab = {n: {"mean": float(ordres[n].mean()), "median": float(np.median(ordres[n]))} for n in names}
    res = dict(pairs=int(len(ep)), episodes=int(len(set(ep))), shares={n: rows[n] for n in rows},
               recovered_r=rr, r_F3d_minus_F3=diff, ordinary_5step_px=ordtab, ordinary_starts=int(len(O["o_ep"])))
    (K / "results2.json").write_text(json.dumps(res, indent=1, default=float))
    np.savez(K / "test_pairs2.npz", true=P["disp"], M=out["M"], F3=out["F3"], F3d=out["F3d"], S=out["S"],
             episode=P["ep"], start=P["s"])
    print(json.dumps(res, indent=1, default=float), flush=True)


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "split":
        cmd_split(rest)
    elif cmd == "verify":
        cmd_verify(rest)
    elif cmd == "data":
        cmd_data(rest)
    elif cmd == "data2":
        cmd_data2(rest)
    elif cmd == "train":
        cmd_train(rest)
    elif cmd == "score":
        cmd_score(rest)
    elif cmd == "score2":
        cmd_score2(rest)
    else:
        raise SystemExit(__doc__)
