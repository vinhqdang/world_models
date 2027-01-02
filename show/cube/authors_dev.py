"""Fair version of RIVAL.md: both kinds of coordinates are fitted on the authors' own training data (1,960 episodes, 80,360 frames, `authors.py`),
then scored on the same development scenes by the same ideal search as before (candidate places from our video, 20 pairs, within 4 cm).
usage: authors_dev.py EPOCHS"""
from lp2 import *
if __name__ == "__main__":
    mu0, F0, _, c, load, Q, Z, EP_ = families(); a = G.M.joint("object_joint_0").qposadr[0]; cp = Q[:, a:a+3]; B = np.load(OUT+"/infer.npy", allow_pickle=True).item(); h = np.array([G.held(q) for q in Q])
    L = [np.load(f"{OUT}/authors_{p}.npz") for p in range(4)]; ZA, EA, AA, QA = (np.concatenate([x[k] for x in L]) for k in "zeaq"); o = np.argsort(EA, kind="stable"); ZA, EA, AA, QA = ZA[o].astype(float), EA[o], AA[o], QA[o]; print("authors' frames", len(ZA), "episodes", len(np.unique(EA)))
    C, c2, _ = commanded(ZA, EA, AA); V = slow(ZA, EA)[1]; k = C.shape[1]; print("held-out squared correlations", c2.round(3), "kept", k); mu = ZA.mean(0)
    F = {"ours, our video": F0["commanded + 4 slow"], "ours, authors' data": finish(np.c_[C, V[:, :4]], ZA, EA), "commanded, authors' data": finish(C, ZA, EA), "slow only, authors' data": finish(V[:, :k+4], ZA, EA)}
    M, r = fit_normal(ZA, EA, 0, int(sys.argv[1])); np.save(OUT+"/lp2_authors.npy", M); print("r, first 12", r[:12].round(3))
    for kk in (2, 4, 8, 16, 32, 64): F[f"projection k {kk}, authors' data"] = finish(M[:, :kk], ZA, EA)
    for nm, (W, v) in F.items():
        m_ = mu0 if nm == "ours, our video" else mu; X = np.c_[(Z[h]-m_)@W, np.ones(h.sum())]; rd = (100*np.sqrt(((X@np.linalg.lstsq(X, cp[h], rcond=None)[0]-cp[h])**2).mean(0))).round(1); av = []; f = (Z-m_)@W
        for t, (z0, z1, c0, c1) in B.items():
            er = []; a0, a1 = (z0-m_)@W, (z1-m_)@W
            for rep in range(40):
                pm = np.random.default_rng(rep).permutation(80); tr = pm[:20]; T, w, Cc = density(a0[tr], a1[tr], v, v/v.min())
                for j in pm[40:44]: x = a0[j]; d = np.r_[f, a1[j:j+1]]-(T*x+np.r_[x, 1]@w); q = ((d@Cc)*d).sum(1).argmin(); er.append(np.linalg.norm((cp[q] if q < len(cp) else c1[j])-c1[j]))
            av.append(100*(np.array(er) < .04).mean())
        print(f"{nm:34s}"+"".join(f"{x:6.0f}" for x in av)+f"  mean {np.mean(av):5.1f}   place read cm {rd}", flush=True)
