"""Shared pieces, independent of the environment: frozen LeWM model as predictor, the planner of its authors (CEM), coordinates without labels
(commanded directions by canonical correlation, slowest directions), and the task fit from before and after pairs. Same formulas as `show/cube`."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../pusht"))
import numpy as np, scipy.linalg as sl, torch, lib
torch.set_grad_enabled(False)
def encode(m, f, bs=64):
    return torch.cat([m.encode({"pixels": ((torch.from_numpy(np.asarray(f[i:i+bs])).permute(0, 3, 1, 2).float()/255-lib.MEAN)/lib.STD)[:, None]})["emb"][:, 0] for i in range(0, len(f), bs)])
def roll(m, z, a):
    ae, zs = m.action_encoder(a), [z]
    for t in range(a.shape[1]): lo = max(0, t-2); zs.append(m.predict(torch.stack(zs[lo:t+1], 1), ae[:, lo:t+1])[:, -1])
    return torch.stack(zs[1:], 1)
def cem(m, z, cost, gen, dim, H=5, N=300, it=10, el=30):
    mu, sd = torch.zeros(H, dim), torch.ones(H, dim)
    for _ in range(it): a = mu+sd*torch.randn(N, H, dim, generator=gen); a[0] = mu; c = cost(roll(m, z.expand(N, -1), a)[:, -1]); e = a[c.topk(el, largest=False).indices]; mu, sd = e.mean(0), e.std(0)
    return mu
def slow(Z, ep):
    s = ep[1:] == ep[:-1]; D = (Z[1:]-Z[:-1])[s]; C = np.cov(Z.T); return sl.eigh(D.T@D/len(D), C+1e-4*np.trace(C)/Z.shape[1]*np.eye(Z.shape[1]))
def commanded(Z, EP, A, per, span=5, lam=.01):
    """A (frames, per * d): the commands of the block after each frame. Canonical pairs of latent change over `span` blocks and summed command;
    kept when the squared correlation on held-out episodes is above 1/2."""
    i = np.array([j for j in range(len(Z)-span) if EP[j] == EP[j+span]]); D = Z[i+span]-Z[i]; u = sum(A[i+q].reshape(len(i), per, -1).sum(1) for q in range(span)); u = u-u.mean(0); ids = np.unique(EP[i]); te = np.isin(EP[i], ids[::4])
    def cca(t):
        Cd = D[t].T@D[t]/t.sum(); Cd = Cd+lam*np.eye(len(Cd)); Cu = u[t].T@u[t]/t.sum(); K = np.linalg.inv(np.linalg.cholesky(Cu)); X = np.linalg.solve(Cd, D[t].T@u[t]/t.sum()); s, E = np.linalg.eigh(K@(u[t].T@D[t]/t.sum())@X@K.T); return X@K.T@E[:, ::-1]
    a = cca(~te); b = np.linalg.lstsq(D[~te]@a, u[~te], rcond=None)[0]; c = np.array([np.corrcoef(D[te]@a[:, q], u[te]@np.linalg.pinv(b)[:, q])[0, 1]**2 for q in range(u.shape[1])]); return cca(np.ones(len(i), bool))[:, :(c > .5).sum()], c
def finish(M, Z, EP): mu = Z.mean(0); W = M@np.linalg.inv(np.linalg.cholesky(np.cov(((Z-mu)@M).T))).T; s = np.where(EP[1:] == EP[:-1])[0]; return W, ((Z[s+1]-Z[s])@W).var(0)
def density(x0, x1, floor, pen):
    n, k = x0.shape; A = np.c_[x0, np.ones(n)]; best = None
    for T in (0., 1.):
        for lam in 10.**np.arange(-2, 5):
            H = np.linalg.solve(A.T@A+np.diag(np.r_[lam*pen, 1e-6]), A.T); y = x1-T*x0; W = H@y; e = (y-A@W)/(1-np.einsum("ij,ji->i", A, H))[:, None]; C = e.T@e/n+np.diag(floor); v = np.linalg.slogdet(C)[1]
            if best is None or v < best[0]: best = v, T, W, np.linalg.inv(C)
    return best[1:]
def fit(arm, a, b, v, keep=None, thr=.5):
    """Examples a -> b in coordinates. Returns g(x) for a new start, the metric P and the coordinates used.
    keep = c: the first c coordinates (commanded) are always used; a later one only if the examples fix it, that is, if its leave-one-out
    error is below `thr` of its variance over the video (which is 1)."""
    s = np.arange(a.shape[1])
    if arm == "pairs":
        t, w, P = density(a, b, v, v/v.min())
        if keep is not None: s = np.where((s < keep) | (np.diag(np.linalg.inv(P))-v < thr))[0]; a, b, v = a[:, s], b[:, s], v[s]; t, w, P = density(a, b, v, v/v.min())
        return (lambda x: t*x[s]+np.r_[x[s], 1]@w), P, s
    C = np.linalg.inv(np.cov((b if arm == "goal set" else b-a).T)+np.diag(v))
    if arm == "change": return (lambda x: x+(b-a).mean(0)), C, s
    if arm == "nearest change": return (lambda x: x+(b-a)[((a-x)**2).sum(1).argmin()]), C, s
    if arm == "goal set": return (lambda x: b.mean(0)), C, s
def cost(arm, z0, za, zb, z1, mu, W, v, keep=None):
    T = lambda q: torch.tensor(np.asarray(q)).float()
    if arm in ("true picture", "one goal image"): g = T(z1 if arm == "true picture" else zb[0]); return lambda y: ((y-g)**2).sum(1)
    f = lambda z: (z-mu)@W; g, P, s = fit(arm, f(za), f(zb), v, keep); mu_, W_, g, P = map(T, (mu, W[:, s], g(f(z0)), P)); return lambda y: torch.einsum("ij,jk,ik->i", d := (y-mu_)@W_-g, P, d)
