"""Rival coordinates: the most predictable linear directions of the latent (after arXiv 2610.26979, "Latent Projection for Latent Planning").
Their full method fits a normal matrix A with z' = A z on whitened latents and keeps the directions with the least noise I - A A'.
Here A is the plain least-squares fit (their own ablation row without the normal constraint); its top left singular vectors are kept.
Development scenes, ideal search, 20 pairs, same loop as auto.py. usage: pred.py"""
from auto import *
def predictable(Z, EP, lag=1, sym=False):
    mu = Z.mean(0); w, Q = np.linalg.eigh(np.cov(Z.T)); Wh = Q/np.sqrt(w+1e-4*w.mean()); X = (Z-mu)@Wh; s = np.where(EP[lag:] == EP[:-lag])[0]
    A = np.linalg.lstsq(X[s], X[s+lag], rcond=None)[0].T
    if sym: S, U = np.linalg.eigh((A+A.T)/2); return Wh@U[:, ::-1], S[::-1]   # symmetric A: their variant without rotating planes
    U, S, _ = np.linalg.svd(A); return Wh@U, S
if __name__ == "__main__":
    mu, F, _, c, load, Q, Z, EP_ = families(); a = G.M.joint("object_joint_0").qposadr[0]; cp = Q[:, a:a+3]; B = np.load(OUT+"/infer.npy", allow_pickle=True).item(); h = np.array([G.held(q) for q in Q])
    M, S = predictable(Z, EP_); print("singular values of A, first 12", S[:12].round(3), "noise 1 - s^2", (1-S[:12]**2).round(3)); F = {"commanded + 4 slow": F["commanded + 4 slow"]}
    for lag in (1, 4, 8):
        for sym in (False, True):
            M, S = predictable(Z, EP_, lag, sym)
            for k in (7, 24): F[f"pred lag {lag}{' sym' if sym else ''} k {k}"] = finish(M[:, :k], Z, EP_)
    for nm, (W, v) in F.items(): X = np.c_[(Z[h]-mu)@W, np.ones(h.sum())]; print(nm, "place read, rms cm", (100*np.sqrt(((X@np.linalg.lstsq(X, cp[h], rcond=None)[0]-cp[h])**2).mean(0))).round(1))
    for nm, (W, v) in F.items():
        for arm in ("pairs", "nearest change"):
            av = []; f = (Z-mu)@W
            for t, (z0, z1, c0, c1) in B.items():
                er = []; a0, a1 = (z0-mu)@W, (z1-mu)@W
                for rep in range(40):
                    pm = np.random.default_rng(rep).permutation(80); tr = pm[:20]; a, b = a0[tr], a1[tr]; C = np.linalg.inv(np.cov((b-a).T)+np.diag(v))
                    if arm == "pairs": T, w, C = density(a, b, v, v/v.min())
                    for j in pm[40:44]:
                        x = a0[j]; g = T*x+np.r_[x, 1]@w if arm == "pairs" else x+(b-a)[((a-x)**2).sum(1).argmin()]; d = np.r_[f, a1[j:j+1]]-g; q = ((d@C)*d).sum(1).argmin(); er.append(np.linalg.norm((cp[q] if q < len(cp) else c1[j])-c1[j]))
                av.append(100*(np.array(er) < .04).mean())
            print(f"{nm:26s}{arm:16s}"+"".join(f"{x:6.0f}" for x in av)+f"  mean {np.mean(av):5.1f}", flush=True)
