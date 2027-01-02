"""The rival gets the commands too: our commanded directions + the k most predictable directions of 2610.26979, against + 4 slowest.
usage: fair.py dev|final PART PARTS EPISODES OUT [k of the final]. Resumes after a stop. dev = videos 2, 3 and 4, 5; final = 24, 25 and 26 to 29."""
from closed3 import *
def families5(ks):
    L = [np.load(f"{OUT}/authors_{p}.npz") for p in range(4)]; Z, E, A = (np.concatenate([x[k] for x in L]) for k in "zea"); o = np.argsort(E, kind="stable"); Z, E, A = Z[o].astype(float), E[o], A[o]; C, c, _ = commanded(Z, E, A); V = slow(Z, E)[1]; M = np.load(OUT+"/lp2_authors.npy")
    F = {"full": (np.eye(192), np.ones(192)), "commanded + 4 slow": finish(np.c_[C, V[:, :4]], Z, E), "commanded only": finish(C, Z, E)}; F |= {f"commanded + {k} predictable": finish(np.c_[C, M[:, :k]], Z, E) for k in ks}; return Z.mean(0), F, c
if __name__ == "__main__":
    mode, part, parts, n, out = sys.argv[1], *map(int, sys.argv[2:5]), sys.argv[5]; torch.set_num_threads(1); ks = (4, 8, 16) if mode == "dev" else (int(sys.argv[6]),); m = lib.load(); mu, F, c = families5(ks); am, asd = P.stats([f"{G.V}/plan{k}.npz" for k in range(6)])
    exs, sts = ((2, 3), (4, 5)) if mode == "dev" else ((24, 25), (26, 27, 28, 29)); arms = [("true picture", "full", "true picture")]*(mode != "dev")+[(k, k, "pairs") for k in F if k != "full"]; K = len(arms)
    fn = f"{out}/{mode}_{part}.json"; res = json.load(open(fn)) if os.path.exists(fn) else []; have = {(x["task"], x["j"]) for x in res}; assert len(res) == K*len(have); done = {}; print("kept", c.round(3), arms, flush=True)
    for t, j in [(t, j) for t in tasks() for j in range(n)][part::parts]:
        if (t, j) in have: continue
        if t not in done: done = {t: (bank(m, exs, t, 60, 1), bank(m, sts, t, n, 2))}
        (_, za, zb), (st, s0, s1) = done[t]; pick = np.random.default_rng([j, 5]).choice(len(za), 20, replace=False); q, vel, _, _, c0, c1 = st[j]
        for arm, fam, how in arms:
            W, v = F[fam]; path = G.run(m, q, vel, cost(how, s0[j], za[pick], zb[pick], s1[j], mu, (W, W), (v, v)), am, asd, torch.Generator().manual_seed(1000*j+7), 10); d = np.linalg.norm(path-c1, axis=1); res.append(dict(task=t, j=j, arm=arm, ever=float(d.min()), end=float(d[-1]), start=float(d[0])))
        json.dump(res, open(fn+".tmp", "w")); os.replace(fn+".tmp", fn)
