"""Which label-free coordinates make 20 pairs enough? Adds 'controlled' directions: linear maps of the latent whose change over one
block follows the commanded action of the video. Same development bank as infer.py."""
from infer import *
fs = sorted(glob.glob(G.V+"/plan?.npz")); L = [np.load(f) for f in fs]; Q, EP, A = (np.concatenate([x[k] for x in L]) for k in "qea"); Z = np.load(OUT+"/video_z.npy"); mu = Z.mean(0); sv, V = slow(Z, EP)
a = G.M.joint("object_joint_0").qposadr[0]; cp = Q[:, a:a+3]; B = np.load(OUT+"/infer.npy", allow_pickle=True).item(); s = np.where(EP[1:] == EP[:-1])[0]
def controlled(span, lam=1.):
    """Sum of commands over span blocks regressed on the change of the latent -> (192, 5); scaled to unit variance over the video."""
    i = np.array([j for j in range(len(Z)-span) if EP[j] == EP[j+span]]); D = Z[i+span]-Z[i]; u = sum(A[i+q].reshape(len(i), 5, 5).sum(1) for q in range(span)); u = (u-u.mean(0))/u.std(0); tr = np.arange(len(i)) % 5 > 0
    f = lambda t: np.linalg.solve(D[t].T@D[t]+lam*np.eye(192)*len(D)/100, D[t].T@u[t]); print("span", span, "command from change, held-out R2 (x y z yaw grip)", np.round(1-((D[~tr]@f(tr)-u[~tr])**2).mean(0)/u[~tr].var(0), 2)); return f(slice(None))
U = {k: controlled(k) for k in (1, 3, 5)}; x = lambda M: np.c_[(Z-mu)@M, np.ones(len(Z))]
def white(M):
    """Orthogonal in the video covariance, order kept; returns the map and how much each coordinate moves between frames."""
    C = np.cov(((Z-mu)@M).T); W = M@np.linalg.inv(np.linalg.cholesky(C)).T; d = ((Z[s+1]-Z[s])@W); return W, d.var(0)
F = {"slow 10": (V[:, :10], sv[:10])}
for k in (1, 3, 5): F[f"control xyz, {k}"] = white(U[k][:, :3]); F[f"control all, {k}"] = white(U[k])
F["control xyz 3 + slow 4"] = white(np.c_[U[3][:, :3], V[:, :4]]); F["control xyz 3 + slow 8"] = white(np.c_[U[3][:, :3], V[:, :8]]); F["control xyz 5 + slow 4"] = white(np.c_[U[5][:, :3], V[:, :4]])
for nm, (M, v) in F.items(): c = np.linalg.lstsq(x(M), cp, rcond=None)[0]; h = cp[:, 2] > .05; print(f"{nm:24s} R2 of cube x y z in held frames", np.round(1-((x(M)@c-cp)[h]**2).mean(0)/cp[h].var(0), 2))
def test(f, v, kind, n, reps=4):
    av, md = [], []
    for t, (z0, z1, c0, c1) in B.items():
        er = []
        for rep in range(reps):
            pm = np.random.default_rng(rep).permutation(80); tr_, te = pm[:n], pm[40:]; a_, b_ = (z0[tr_]-mu)@f, (z1[tr_]-mu)@f; k = f.shape[1]
            if kind == "map": T, W, Pm = density(a_, b_, v, v/v.min())
            elif kind == "change": T, W = 1., np.r_[np.zeros((k, k)), (b_-a_).mean(0)[None]]; Pm = np.linalg.inv(np.cov((b_-a_).T)+np.diag(v))
            for j in te:
                cc = np.r_[cp, c1[j:j+1]]; d = (np.r_[Z, z1[j:j+1]]-mu)@f-T*((z0[j]-mu)@f)-np.r_[(z0[j]-mu)@f, 1]@W; er.append(np.linalg.norm(cc[np.einsum("ij,jk,ik->i", d, Pm, d).argmin()]-c1[j]))
        av.append(100*(np.array(er) < .04).mean()); md.append(100*np.median(er))
    return av, md
for n in (5, 10, 20):
    print(f"\n{n} pairs, percent within 4 cm | median error cm\n{'':32s}"+"".join(f"{t:>16s}" for t in B)+"  mean")
    for nm, (f, v) in F.items():
        for kind in ("map", "change"):
            av, md = test(f, v, kind, n); print(f"{nm:24s}{kind:8s}"+"".join(f"{x:9.0f} |{y:5.1f}" for x, y in zip(av, md))+f"{np.mean(av):6.1f}", flush=True)
