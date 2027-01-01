"""Closed loop with coordinates chosen by rule (auto.py). usage: closed2.py dev|final PART PARTS FIRST EPISODES OUT. Examples: videos 14, 15; starts: 16, 17."""
from auto import *
ARMS2 = {"true picture": ("full", "true picture"), "auto": ("commanded + 4 slow", "pairs"), "commanded": ("commanded", "pairs"), "slow only": ("slow only", "pairs"), "nearest change": ("commanded + 4 slow", "nearest change"), "full latent": ("full", "pairs"), "labelled place": ("label", "pairs")}
if __name__ == "__main__":
    mode, part, parts, first, E, out = sys.argv[1], *map(int, sys.argv[2:6]), sys.argv[6]; torch.set_num_threads(1); m = lib.load(); mu, F, (am, asd), c, _, Q, Z, EP = families(); exs, sts = ((2, 3), (4, 5)) if mode == "dev" else ((14, 15), (16, 17))
    a = G.M.joint("object_joint_0").qposadr[0]; h = np.array([G.held(q) for q in Q]); X = np.c_[Z[h]-mu, np.ones(h.sum())]; F["label"] = np.linalg.solve(X.T@X+np.eye(193), X.T@Q[h, a:a+3])[:192], np.full(3, 1e-4); F["full"] = np.eye(192), np.maximum(slow(Z, EP)[0], 1e-3)
    fn = f"{out}/{mode}_{first}_{part}.json"; res = json.load(open(fn)) if os.path.exists(fn) else []; have = {(x["task"], x["j"]) for x in res[:len(res)//len(ARMS2)*len(ARMS2)]}; res = res[:len(res)//len(ARMS2)*len(ARMS2)]; done = {}   # resumes after a stop: every run is seeded
    for t, j in [(t, j) for t in tasks() for j in range(first, first+E)][part::parts]:
        if (t, j) in have: continue
        if t not in done: done = {t: (bank(m, exs, t, 60, 1), bank(m, sts, t, 40, 2))}
        (_, za, zb), (st, s0, s1) = done[t]; pick = np.random.default_rng([j, 5]).choice(len(za), 20, replace=False); q, vel, _, _, c0, c1 = st[j]
        for arm, (fam, how) in ARMS2.items():
            W, v = F[fam]; path = G.run(m, q, vel, cost(how, s0[j], za[pick], zb[pick], s1[j], mu, (W, W), (v, v)), am, asd, torch.Generator().manual_seed(1000*j+7), 10); d = np.linalg.norm(path-c1, axis=1); res.append(dict(task=t, j=j, arm=arm, ever=float(d.min()), end=float(d[-1]), start=float(d[0])))
        json.dump(res, open(fn, "w"))
