"""Runs PLAN4.md. usage: closed3.py dev|final PART PARTS EPISODES OUT. Resumes after a stop: every run is seeded. dev = videos 2, 3 and 4, 5."""
from auto import *
ARMS3 = {"true picture": ("full", "true picture"), "ours": ("ours", "pairs"), "nearest change": ("ours", "nearest change"), "slow only": ("slow", "pairs"), "predictable 16": ("proj", "pairs")}
def authors():
    L = [np.load(f"{OUT}/authors_{p}.npz") for p in range(4)]; Z, E, A = (np.concatenate([x[k] for x in L]) for k in "zea"); o = np.argsort(E, kind="stable"); Z, E, A = Z[o].astype(float), E[o], A[o]; C, c, _ = commanded(Z, E, A); V = slow(Z, E)[1]; k = C.shape[1]
    return Z.mean(0), {"ours": finish(np.c_[C, V[:, :4]], Z, E), "slow": finish(V[:, :k+4], Z, E), "proj": finish(np.load(OUT+"/lp2_authors.npy")[:, :16], Z, E), "full": (np.eye(192), np.ones(192))}, c
if __name__ == "__main__":
    mode, part, parts, n, out = sys.argv[1], *map(int, sys.argv[2:5]), sys.argv[5]; torch.set_num_threads(1); m = lib.load(); mu, F, c = authors(); am, asd = P.stats([f"{G.V}/plan{k}.npz" for k in range(6)]); exs, sts = ((2, 3), (4, 5)) if mode == "dev" else ((18, 19), (20, 21, 22, 23)); K = len(ARMS3)
    fn = f"{out}/{mode}_{part}.json"; res = json.load(open(fn)) if os.path.exists(fn) else []; res = res[:len(res)//K*K]; have = {(x["task"], x["j"]) for x in res}; done = {}; print("kept", F["ours"][0].shape[1]-4, c.round(3), flush=True)
    for t, j in [(t, j) for t in tasks() for j in range(n)][part::parts]:
        if (t, j) in have: continue
        if t not in done: done = {t: (bank(m, exs, t, 60, 1), bank(m, sts, t, n, 2))}
        (_, za, zb), (st, s0, s1) = done[t]; pick = np.random.default_rng([j, 5]).choice(len(za), 20, replace=False); q, vel, _, _, c0, c1 = st[j]
        for arm, (fam, how) in ARMS3.items():
            W, v = F[fam]; path = G.run(m, q, vel, cost(how, s0[j], za[pick], zb[pick], s1[j], mu, (W, W), (v, v)), am, asd, torch.Generator().manual_seed(1000*j+7), 10); d = np.linalg.norm(path-c1, axis=1); res.append(dict(task=t, j=j, arm=arm, ever=float(d.min()), end=float(d[-1]), start=float(d[0])))
        json.dump(res, open(fn+".tmp", "w")); os.replace(fn+".tmp", fn)
