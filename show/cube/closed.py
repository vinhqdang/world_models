"""Tasks from n before and after pairs, carried out through the frozen LeWM cube model in closed loop.
usage: closed.py dev|final PART PARTS EPISODES N_PAIRS OUT [FIRST]. Episodes FIRST to FIRST + EPISODES - 1. Scenes: dev = videos 2, 3 (examples) and 4, 5 (starts); final = 10, 11 and 12, 13.
Coordinates come from videos 0 to 5 in both cases, without labels."""
import sys, json, zlib
from infer import *
ARMS = ("true picture", "pairs", "pairs, main directions", "fixed ridge", "change", "nearest change", "one goal image")      # goal set: ideal search only
def coordinates():
    fs = [f"{G.V}/plan{k}.npz" for k in range(6)]; L = [np.load(f) for f in fs]; EP, A = (np.concatenate([x[k] for x in L]) for k in "ea"); Z = np.load(OUT+"/video_z.npy"); mu = Z.mean(0); V = slow(Z, EP)[1]
    i = np.array([j for j in range(len(Z)-5) if EP[j] == EP[j+5]]); D = Z[i+5]-Z[i]; u = sum(A[i+q].reshape(len(i), 5, 5).sum(1) for q in range(5)); u = (u-u.mean(0))/u.std(0)
    M = np.c_[np.linalg.solve(D.T@D+np.eye(192)*len(D)/100, D.T@u)[:, :3], V[:, :4]]; W = M@np.linalg.inv(np.linalg.cholesky(np.cov(((Z-mu)@M).T))).T; s = np.where(EP[1:] == EP[:-1])[0]
    e_, Q_ = np.linalg.eigh(np.cov(Z.T)); N = Q_[:, ::-1][:, :7]/np.sqrt(e_[::-1][:7])                       # rival: as many main directions of the latent
    return mu, (W, N), (((Z[s+1]-Z[s])@W).var(0), ((Z[s+1]-Z[s])@N).var(0)), P.stats(fs)
def bank(m, parts, t, n, seed):
    L = [np.load(f"{G.V}/plan{k}.npz") for k in parts]; Q, VV = (np.concatenate([x[k] for x in L]) for k in "qv"); a = G.M.joint("object_joint_0").qposadr[0]; r = np.random.default_rng([seed, zlib.crc32(t.encode())]); out = []
    for i in r.permutation(len(Q)):
        if G.held(Q[i]) and fits(t, Q[i, a:a+3]):
            G.put(Q[i]); f0, c0 = G.e.render().copy(), G.cube(); q1 = G.moved(Q[i], tasks()[t](c0)); G.put(q1); out.append((Q[i], VV[i], f0, G.e.render().copy(), c0, G.cube()))
            if len(out) == n: break
    return out, *(P.encode(m, [o[k] for o in out]).double().numpy() for k in (2, 3))
def cost(arm, z0, za, zb, z1, mu, W, v):
    """z0 new start, za and zb examples (n, 192), z1 true end (only for 'true picture')."""
    main = arm.endswith("main directions"); W, v = W[main], v[main]; arm = arm.split(",")[0]; T = lambda q: torch.tensor(q).float(); raw = lambda g: (lambda y: ((y-T(g))**2).sum(1))
    if arm == "true picture": return raw(z1)
    if arm == "one goal image": return raw(zb[0])
    f = lambda z: (z-mu)@W; a, b, x = f(za), f(zb), f(z0)
    if arm == "pairs": t, w, Pm = density(a, b, v, v/v.min()); g = t*x+np.r_[x, 1]@w
    elif arm == "fixed ridge": n, k = a.shape; H = np.c_[a, np.ones(n)]; g, Pm = x+np.r_[x, 1]@np.linalg.solve(H.T@H+np.diag(np.r_[.1*np.ones(k), 1e-6]), H.T@(b-a)), np.eye(k)
    elif arm == "change": g, Pm = x+(b-a).mean(0), np.linalg.inv(np.cov((b-a).T)+np.diag(v))
    elif arm == "nearest change": j = ((a-x)**2).sum(1).argmin(); g, Pm = x+b[j]-a[j], np.linalg.inv(np.cov((b-a).T)+np.diag(v))
    elif arm == "goal set": g, Pm = b.mean(0), np.linalg.inv(np.cov(b.T)+np.diag(v))
    mu_, W_, g, Pm = map(T, (mu, W, g, Pm)); return lambda y: torch.einsum("ij,jk,ik->i", d := (y-mu_)@W_-g, Pm, d)
if __name__ == "__main__":
    mode, part, parts, E, n, out = sys.argv[1], *map(int, sys.argv[2:6]), sys.argv[6]; first = int(sys.argv[7]) if len(sys.argv) > 7 else 0; torch.set_num_threads(1); m = lib.load(); mu, W, v, (am, asd) = coordinates(); exs, sts = ((2, 3), (4, 5)) if mode == "dev" else ((10, 11), (12, 13)); res = []
    jobs = [(t, j) for t in tasks() for j in range(first, first+E)][part::parts]; done = {}
    for t, j in jobs:
        if t not in done: done = {t: (bank(m, exs, t, 60, 1), bank(m, sts, t, first+E, 2))}
        (_, za, zb), (st, s0, s1) = done[t]; pick = np.random.default_rng([j, 5]).choice(len(za), n, replace=False); q, vel, _, _, c0, c1 = st[j]
        for arm in ARMS:
            path = G.run(m, q, vel, cost(arm, s0[j], za[pick], zb[pick], s1[j], mu, W, v), am, asd, torch.Generator().manual_seed(1000*j+7), 10); d = np.linalg.norm(path-c1, axis=1); res.append(dict(task=t, j=j, arm=arm, ever=float(d.min()), end=float(d[-1]), start=float(d[0])))
        json.dump(res, open(f"{out}/{mode}{n}_{first}_{part}.json", "w"))
