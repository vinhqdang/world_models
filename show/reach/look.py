"""Which directions carry the joints of the reacher, and does the command find them? Development only. usage: look.py"""
import glob; from encode import *
def data():
    L = [(int(os.path.basename(f)[:-4]), np.load(f)) for f in glob.glob(OUT+"/ep/*.npz") if ".tmp." not in f]; L.sort(key=lambda x: x[0]); return *(np.concatenate([x[k] for _, x in L]).astype(float) for k in "zqa"), np.repeat([e for e, _ in L], 41)
if __name__ == "__main__":
    Z, Q, A, E = data(); mu = Z.mean(0); print("frames", len(Z)); C, c = commanded(Z, E, A, 5); print("held-out squared corr, 5 blocks", c.round(3)); print("1 block", commanded(Z, E, A, 5, 1)[1].round(3), "2", commanded(Z, E, A, 5, 2)[1].round(3))
    V = slow(Z, E)[1]; w, U = np.linalg.eigh(np.cov(Z.T)); print("effective dims", w.sum()**2/(w**2).sum()); Y = np.c_[np.cos(Q[:, 0]), np.sin(Q[:, 0]), np.cos(Q[:, 1]), np.sin(Q[:, 1]), np.cos(Q.sum(1)), np.sin(Q.sum(1))]; tr = E % 4 > 0
    for nm, M in [(f"slow {k}", V[:, :k]) for k in (2, 4, 6, 8, 12, 24)]+[("main 8", U[:, ::-1][:, :8]), ("full", np.eye(192))]:
        X = np.c_[(Z-mu)@M, np.ones(len(Z))]; b = np.linalg.solve(X[tr].T@X[tr]+1e-3*np.eye(X.shape[1]), X[tr].T@Y[tr]); print(nm, "R2 cos1 sin1 cos2 sin2 cos12 sin12", (1-((X[~tr]@b-Y[~tr])**2).mean(0)/Y[~tr].var(0)).round(2))
