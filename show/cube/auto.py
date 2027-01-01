"""Coordinates with no hand choice. Commanded directions: canonical pairs between the change of the latent over 5 blocks and the summed command;
kept if the squared correlation on held-out video is above 1/2. Episodes, not frames, are held out.
usage: auto.py (development: ideal search, 20 and 10 pairs)"""
from closed import *
def video():
    L = [np.load(f"{G.V}/plan{k}.npz") for k in range(6)]; st = P.stats([f"{G.V}/plan{k}.npz" for k in range(6)]); EP = np.concatenate([x["e"]+1000*k for k, x in enumerate(L)]); return np.concatenate([x["q"] for x in L]), EP, np.concatenate([x["a"] for x in L]), np.load(OUT+"/video_z.npy"), st
def commanded(Z, EP, A, span=5, lam=.01):
    i = np.array([j for j in range(len(Z)-span) if EP[j] == EP[j+span]]); D = Z[i+span]-Z[i]; u = sum(A[i+q].reshape(len(i), 5, -1).sum(1) for q in range(span)); u = u-u.mean(0); ids = np.unique(EP[i]); te = np.isin(EP[i], ids[::4])
    def cca(t):
        Cd = D[t].T@D[t]/t.sum(); Cd = Cd+lam*np.eye(len(Cd)); Cu = u[t].T@u[t]/t.sum(); K = np.linalg.inv(np.linalg.cholesky(Cu)); X = np.linalg.solve(Cd, D[t].T@u[t]/t.sum()); s, E = np.linalg.eigh(K@(u[t].T@D[t]/t.sum())@X@K.T); E = E[:, ::-1]; return X@K.T@E, K.T@E
    a, b = cca(~te); c = np.array([np.corrcoef(D[te]@a[:, q], u[te]@b[:, q])[0, 1]**2 for q in range(u.shape[1])]); full, load = cca(np.ones(len(i), bool)); return full[:, :(c > .5).sum()], c, load
def finish(M, Z, EP): mu = Z.mean(0); W = M@np.linalg.inv(np.linalg.cholesky(np.cov(((Z-mu)@M).T))).T; s = np.where(EP[1:] == EP[:-1])[0]; return W, ((Z[s+1]-Z[s])@W).var(0)
def families():
    Q, EP, A, Z, st = video(); C, c, load = commanded(Z, EP, A); V = slow(Z, EP)[1]; k = C.shape[1]
    F = {"commanded": C, "commanded + 4 slow": np.c_[C, V[:, :4]], "slow only": V[:, :k+4]}; return Z.mean(0), {a: finish(M, Z, EP) for a, M in F.items()}, st, c, load, Q, Z, EP
if __name__ == "__main__":
    mu, F, _, c, load, Q, Z, EP_ = families(); print("held-out squared correlation of the canonical pairs", c.round(3), "kept", (c > .5).sum()); print("weights on commands x y z yaw grip\n", (load/abs(load).max(0)).T.round(2)); a = G.M.joint("object_joint_0").qposadr[0]; cp = Q[:, a:a+3]; B = np.load(OUT+"/infer.npy", allow_pickle=True).item(); h = np.array([G.held(q) for q in Q])
    for nm, (W, v) in F.items(): X = np.c_[(Z[h]-mu)@W, np.ones(h.sum())]; print(nm, "place read, rms cm", (100*np.sqrt(((X@np.linalg.lstsq(X, cp[h], rcond=None)[0]-cp[h])**2).mean(0))).round(1))
    torch.set_num_threads(1); N = [int(x) for x in sys.argv[1:]] or [20]; R = np.random.default_rng(0); X = np.c_[Z[h]-mu, np.ones(h.sum())]; rd = np.linalg.solve(X.T@X+np.eye(193), X.T@cp[h]); Cz = np.cov(Z.T); w_, Q_ = np.linalg.eigh(Cz)
    F["full latent"] = np.eye(192), np.maximum(slow(Z, EP_)[0], 1e-3); F["main directions"] = finish(Q_[:, ::-1][:, :7], Z, EP_); F["random directions"] = finish(R.normal(size=(192, 7)), Z, EP_)
    for n in N:
        for nm in list(F)+["labelled place"]:
            for arm in ("pairs", "change", "nearest change"):
                if nm in ("full latent", "main directions", "random directions", "labelled place") and arm != "pairs": continue
                W, v = F.get(nm, (rd[:192], np.full(3, 1e-4))); av = []; f = (Z-mu)@W
                for t, (z0, z1, c0, c1) in B.items():
                    er = []; a0, a1 = (z0-mu)@W, (z1-mu)@W
                    for rep in range(40):
                        pm = np.random.default_rng(rep).permutation(80); tr = pm[:n]; a, b = a0[tr], a1[tr]; C = np.linalg.inv(np.cov((b-a).T)+np.diag(v))
                        if arm == "pairs": T, w, C = density(a, b, v, v/v.min())
                        for j in pm[40:44]:
                            x = a0[j]; g = T*x+np.r_[x, 1]@w if arm == "pairs" else x+(b-a).mean(0) if arm == "change" else x+(b-a)[((a-x)**2).sum(1).argmin()]; d = np.r_[f, a1[j:j+1]]-g; q = ((d@C)*d).sum(1).argmin(); er.append(np.linalg.norm((cp[q] if q < len(cp) else c1[j])-c1[j]))
                    av.append((100*(np.array(er) < .04).mean(), 100*np.median(er)))
                print(f"{n:3d} pairs {nm:20s}{arm:16s}"+"".join(f"{x:7.0f} |{y:5.1f}" for x, y in av)+f"  mean {np.mean([x for x, _ in av]):5.1f}", flush=True)
