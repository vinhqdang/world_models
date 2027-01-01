"""Linear independent components inside the k slowest directions, no labels. Places and the circle of the angle are far from Gaussian
(flat), useless directions are close to Gaussian: keep the flattest components. Labels only to report."""
import os, numpy as np, scipy.linalg as sl
c = os.environ["CACHE"]; P, Z = (np.load(c)[q] for q in "pz"); d = np.load(c.replace(".npz", "_near.npz")); mu = Z.mean(0); D = d["za"]-d["zb"]; C = np.cov(Z.T)
Y = np.c_[P[:, :4], np.cos(P[:, 4])*100, np.sin(P[:, 4])*100]; ALL = np.r_[Z, d["za"]]
def basis(k, m=6, tries=8):
    """k slowest directions, white, then the m orthogonal directions with the smallest mean fourth power (descent, restarts)."""
    V = sl.eigh(D.T@D/len(D), C+1e-6*np.trace(C)/192*np.eye(192))[1][:, :k]; x = (ALL-mu)@V; V = V@np.linalg.inv(np.linalg.cholesky(np.cov(x.T))).T
    x = (ALL-mu)@V; r = np.random.default_rng(0); best = None
    for _ in range(tries):
        R = np.linalg.qr(r.normal(size=(k, m)))[0]; f = ((x@R)**4).mean(0).sum(); eta = .1
        for _ in range(400):
            G = 4*x.T@(x@R)**3/len(x); u, _, v = np.linalg.svd(R-eta*(G-R@(R.T@G+G.T@R)/2), full_matrices=False); Rn = u@v; fn = ((x@Rn)**4).mean(0).sum()
            if fn < f: gain = f-fn; R, f, eta = Rn, fn, eta*1.3
            else: eta /= 3; gain = 1.
            if gain < 1e-6 or eta < 1e-6: break
        if best is None or f < best[0]: best = f, R
    ku = ((x@best[1])**4).mean(0)-3; o = np.argsort(ku); return V@best[1][:, o], ku[o]
def r2(X):
    X = np.c_[X, np.ones(len(X))]; W = np.linalg.lstsq(X[:6000], Y[:6000], rcond=None)[0]; return 1-((X[6000:]@W-Y[6000:])**2).mean(0)/Y[6000:].var(0)
if __name__ == "__main__":
    for k in (10, 16, 24, 48, 96, 192):
        for m in (4, 6, 8):
            B, ku = basis(k, m); X = (Z-mu)@B; print(f"k {k} keep {m}: kurtosis", np.round(ku, 2), "R2", np.round(r2(X), 2), f"mean {r2(X).mean():.2f}", flush=True)
        if k in (16, 48): print(np.round(np.abs(np.corrcoef(((Z-mu)@basis(k)[0]).T, Y.T)[:6, 6:]), 2))
