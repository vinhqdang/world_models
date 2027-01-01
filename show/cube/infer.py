"""Development of the inference on scenes with the cube in the gripper. Slow directions come from ordinary video: frames 5 steps apart.
Examples are before and after pictures of other scenes. Ideal search over real pictures: video frames plus right ends. Development only."""
import glob, os, numpy as np, scipy.linalg as sl, torch, plan as P, lib, ceiling as G
torch.set_num_threads(4); OUT = os.environ["CACHE"]; r = np.random.default_rng(300)
# wanted change of the cube place c (metres); start-dependent, 5 to 15 cm, inside reach
def tasks():
    return {"left 10 cm": lambda c: np.array([0, .1, 0]), "forward 8 cm": lambda c: np.array([.08, 0, 0]), "up 8 cm": lambda c: np.array([0, 0, .08]),
            "to middle line": lambda c: np.array([0, -c[1], 0]), "mirror": lambda c: np.array([0, -2*c[1], 0])}
def fits(t, c):
    d = tasks()[t](c); e = c+d; return .05 <= np.linalg.norm(d)+1e-9 and np.linalg.norm(d) <= .16 and .27 < e[0] < .58 and abs(e[1]) < .33 and .03 < e[2] < .33
def density(x0, x1, floor, pen):
    n, k = x0.shape; A = np.c_[x0, np.ones(n)]; best = None
    for T in (0., 1.):
        for lam in 10.**np.arange(-2, 5):
            H = np.linalg.solve(A.T@A+np.diag(np.r_[lam*pen, 1e-6]), A.T); y = x1-T*x0; W = H@y
            e = (y-A@W)/(1-np.einsum("ij,ji->i", A, H))[:, None]; C = e.T@e/n+np.diag(floor); v = np.linalg.slogdet(C)[1]
            if best is None or v < best[0]: best = v, T, W, np.linalg.inv(C)
    return best[1:]
def slow(Z, ep, k=None):
    """Slowest linear directions between consecutive video frames; no labels."""
    s = ep[1:] == ep[:-1]; D = (Z[1:]-Z[:-1])[s]; C = np.cov(Z.T); v, V = sl.eigh(D.T@D/len(D), C+1e-4*np.trace(C)/192*np.eye(192)); return v, V
if __name__ == "__main__":
    m = lib.load(); fs = sorted(glob.glob(G.V+"/plan?.npz")); L = [np.load(f) for f in fs]; Q, EP = (np.concatenate([x[k] for x in L]) for k in "qe"); zf = OUT+"/video_z.npy"
    if not os.path.exists(zf): np.save(zf, np.concatenate([P.encode(m, x["f"]).numpy() for x in L]).astype(float))
    Z = np.load(zf); mu = Z.mean(0); sv, V = slow(Z, EP); a = G.M.joint("object_joint_0").qposadr[0]; cp = Q[:, a:a+3]
    hid = [i for i in range(len(Q)) if G.held(Q[i])]; fn = OUT+"/infer.npy"; print("frames", len(Z), "held", len(hid), flush=True)
    if not os.path.exists(fn):
        B = {}
        for t in tasks():
            c = [i for i in hid if fits(t, cp[i])]; pick = r.choice(c, 80, replace=len(c) < 80); F0, F1, C0, C1 = [], [], [], []
            for i in pick: q = G.moved(Q[i], tasks()[t](cp[i])); G.put(Q[i]); F0.append(G.e.render()); C0.append(G.cube()); G.put(q); F1.append(G.e.render()); C1.append(G.cube())
            B[t] = P.encode(m, F0).numpy().astype(float), P.encode(m, F1).numpy().astype(float), np.array(C0), np.array(C1); print(t, "scenes that fit", len(c), flush=True)
        np.save(fn, np.array(B, object), allow_pickle=True)
    B = np.load(fn, allow_pickle=True).item(); X = np.c_[Z, np.ones(len(Z))]; w = np.linalg.solve(X.T@X+np.eye(193), X.T@cp); tr = np.arange(len(Z)) % 5 > 0
    w_ = np.linalg.solve(X[tr].T@X[tr]+np.eye(193), X[tr].T@cp[tr]); print("cube place read from the latent, rms cm", np.round(100*np.sqrt(((X[~tr]@w_-cp[~tr])**2).mean(0)), 1), "slowness", np.round(sv[:10], 3))
    for k in (4, 6, 10, 16, 24): x = np.c_[(Z-mu)@V[:, :k], np.ones(len(Z))]; c = np.linalg.lstsq(x, cp, rcond=None)[0]; print(k, "slowest: R2 of cube x y z", np.round(1-((x@c-cp)**2).mean(0)/cp.var(0), 2))
    for n in (10, 20):
        print(f"\n{n} pairs, percent within 4 cm\n{'':16s}"+"".join(f"{t:>16s}" for t in B)+"  mean")
        for name in ("slow 4", "slow 6", "slow 8", "slow 10", "slow 16", "slow 24", "goal set", "one goal image", "mean change", "real rule"):
            av = []
            for t, (z0, z1, c0, c1) in B.items():
                er = []
                for rep in range(4):
                    pm = np.random.default_rng(rep).permutation(80); tr_, te = pm[:n], pm[40:]; k = int(name[5:]) if name[:4] == "slow" else 10; f = lambda z: (z-mu)@V[:, :k]
                    if name[:4] == "slow": T, W, Pm = density(f(z0[tr_]), f(z1[tr_]), sv[:k], sv[:k]/sv[0])
                    for j in te:
                        cand = np.r_[Z, z1[j:j+1]]; cc = np.r_[cp, c1[j:j+1]]
                        if name[:4] == "slow": d = f(cand)-T*f(z0[j])-np.r_[f(z0[j]), 1]@W; v = np.einsum("ij,jk,ik->i", d, Pm, d)
                        elif name == "goal set": y = f(z1[tr_]); d = f(cand)-y.mean(0); v = np.einsum("ij,jk,ik->i", d, np.linalg.inv(np.cov(y.T)+np.diag(sv[:k])), d)
                        elif name == "one goal image": v = ((cand-z1[tr_[0]])**2).sum(1)
                        elif name == "mean change": v = ((cand-z0[j]-(z1[tr_]-z0[tr_]).mean(0))**2).sum(1)
                        else: p0 = np.r_[z0[j], 1]@w; v = ((np.c_[cand, np.ones(len(cand))]@w-p0-tasks()[t](p0))**2).sum(1)
                        er.append(np.linalg.norm(cc[v.argmin()]-c1[j]) < .04)
                av.append(100*np.mean(er))
            print(f"{name:16s}"+"".join(f"{x:16.0f}" for x in av)+f"{np.mean(av):6.1f}", flush=True)
