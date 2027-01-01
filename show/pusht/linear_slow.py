"""Linear slow directions of the frozen latent (exact): readout of positions from the k slowest directions. Labels only to report."""
import os, numpy as np, scipy.linalg as sl
c = os.environ["CACHE"]; P, Z = (np.load(c)[q] for q in "pz"); d = np.load(c.replace(".npz", "_near.npz")); mu = Z.mean(0)
Y = np.c_[P[:, :4], np.cos(P[:, 4])*100, np.sin(P[:, 4])*100]
def r2(X):
    X = np.c_[X, np.ones(len(X))]; W = np.linalg.lstsq(X[:6000], Y[:6000], rcond=None)[0]; return 1-((X[6000:]@W-Y[6000:])**2).mean(0)/Y[6000:].var(0)
D = d["za"]-d["zb"]; C = np.cov(Z.T)
ev, V = sl.eigh(D.T@D/len(D), C+1e-6*np.trace(C)/192*np.eye(192)); print("slowness of first 24", np.round(ev[:24], 3))
for k in (4, 6, 8, 10, 12, 16, 24, 48, 192): print(k, "slowest: R2", np.round(r2((Z-mu)@V[:, :k]), 2))
