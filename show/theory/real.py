"""Parameters from development scenes, no fitting to errors; predicted against measured squared error (cm^2) of the cube place read from the predicted end.
usage: real.py dev|final"""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, H+"/../cube"]
from closed import *; import formulas as F
final = sys.argv[1] == "final"; mu, (W, _), (v, _), _ = coordinates(); Z = np.load(OUT+"/video_z.npy"); L = [np.load(f"{G.V}/plan{k}.npz") for k in range(6)]; a = G.M.joint("object_joint_0").qposadr[0]; cp = np.concatenate([x["q"] for x in L])[:, a:a+3]; Q = np.concatenate([x["q"] for x in L]); h = np.array([G.held(q) for q in Q])
f = lambda z: (z-mu)@W; k = W.shape[1]; R = np.linalg.lstsq(np.c_[f(Z[h]), np.ones(h.sum())], 100*cp[h], rcond=None)[0][:k].T          # coordinates -> place, cm
D = np.load(OUT+"/infer.npy", allow_pickle=True).item(); N = (5, 7, 10, 15, 20, 30, 40); tot = {}
if final: m = lib.load(); B = {t: (bank(m, (10, 11), t, 60, 1), bank(m, (12, 13), t, 40, 2)) for t in tasks()}
for t in D:
    x, y = f(D[t][0]), f(D[t][1]); n0 = len(x); S = np.cov(x.T); A = np.c_[x, np.ones(n0)]; w = np.linalg.lstsq(A, y, rcond=None)[0]; e = y-A@w; Sig = e.T@e/(n0-k-1); BB = w[:k].T; GG = BB-np.eye(k); s2 = np.trace(R@Sig@R.T)
    bias = s2*k/(n0-k-2); dep = max(0, np.trace(R@GG@S@GG.T@R.T)-bias); spread = max(0, np.trace(R@BB@S@BB.T@R.T)-bias); print(f"\n{t}: noise s2 {s2:.1f} cm2, start-dependence {dep:.1f}, spread of ends {spread:.1f}   (predicted / measured)\n   n      pairs          least squares   mean change     nearest change  goal set")
    LS, LE = np.linalg.cholesky(S), np.linalg.cholesky(Sig); r = np.random.default_rng(0)
    for n in N:
        sm, reps = 0., 300
        for _ in range(reps): X = r.normal(size=(n+1, k))@LS.T+x.mean(0); Y = np.c_[X, np.ones(n+1)]@w+r.normal(size=(n+1, k))@LE.T; T, ww, _ = density(X[:n], Y[:n], v, v/v.min()); sm += ((R@(T*X[n]+np.r_[X[n], 1]@ww-Y[n]))**2).sum()/reps
        pr = [sm, F.least_squares(n, k, s2), F.mean_change(n, s2, dep), F.nearest_change(n, S, R@GG, s2), F.fixed_goal(n, s2, spread)]; er = []
        for rep in range(400):
            g = np.random.default_rng([rep, n])
            if final: (_, za, zb), (_, s0, s1) = B[t]; i = g.choice(len(za), n, replace=False); j = rep % 40; X, Y, x_, y_ = f(za[i]), f(zb[i]), f(s0[j]), f(s1[j])
            else: i = g.permutation(n0)[:n+1]; X, Y, x_, y_ = x[i[:n]], y[i[:n]], x[i[n]], y[i[n]]
            T, ww, _ = density(X, Y, v, v/v.min()); ls = np.linalg.lstsq(np.c_[X, np.ones(n)], Y, rcond=None)[0]; j = ((X-x_)**2).sum(1).argmin()
            er.append([((R@(p-y_))**2).sum() for p in (T*x_+np.r_[x_, 1]@ww, np.r_[x_, 1]@ls, x_+(Y-X).mean(0), x_+Y[j]-X[j], Y.mean(0))])
        ms = np.mean(er, 0); print(f"{n:4d}"+"".join(f"{min(p, 9999):8.1f}/{min(q, 9999):6.1f} " for p, q in zip(pr, ms)), flush=True); tot.setdefault(n, []).append(np.r_[pr, ms])
P = np.concatenate([np.array(tot[n])[:, [0, 2, 3, 4]].ravel() for n in N]); M = np.concatenate([np.array(tot[n])[:, [5, 7, 8, 9]].ravel() for n in N]); print("\nall arms but least squares: median |log ratio|", np.round(np.median(abs(np.log(P/M))), 3), "within 25 percent", np.round((abs(np.log(P/M)) < np.log(1.25)).mean(), 2), "correlation of logs", np.round(np.corrcoef(np.log(P), np.log(M))[0, 1], 3))
ratio = abs(np.log(P/M)); X = np.concatenate([np.array(tot[n])[:, [0, 2, 5, 7]] for n in N]); big = abs(np.log(X[:, 0]/X[:, 1])) > np.log(1.25); right = ((X[:, 0] < X[:, 1]) == (X[:, 2] < X[:, 3]))[big]
for nm, j in (("pairs", 0), ("mean change", 1), ("nearest change", 2), ("goal set", 3)): print(nm, "median |log ratio|", np.round(np.median(ratio[j::4]), 3))
print("a", np.median(ratio) <= np.log(1.25), "| b", np.round((ratio < np.log(1.5)).mean(), 3), (ratio < np.log(1.5)).mean() >= .8, "| c", right.sum(), "of", len(right), right.mean() >= .9)
