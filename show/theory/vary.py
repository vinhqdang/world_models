"""Error of `pairs` against the true place (cm^2) when both the number of coordinates k and of pairs n change. usage: vary.py dev|final
Coordinates: 3 commanded directions and the k - 3 slowest. Predictions use development scenes only."""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, H+"/../cube"]
from closed import *
final = sys.argv[1] == "final"; torch.set_num_threads(1); KS, NS = (3, 5, 7, 11, 19, 35), (6, 10, 20, 40)
L = [np.load(f"{G.V}/plan{k}.npz") for k in range(6)]; EP, A, Q = (np.concatenate([x[c] for x in L]) for c in "eaq"); Z = np.load(OUT+"/video_z.npy"); mu = Z.mean(0); V = slow(Z, EP)[1]; a = G.M.joint("object_joint_0").qposadr[0]; cp = 100*Q[:, a:a+3]; h = np.array([G.held(q) for q in Q]); s = np.where(EP[1:] == EP[:-1])[0]
i = np.array([j for j in range(len(Z)-5) if EP[j] == EP[j+5]]); D = Z[i+5]-Z[i]; u = sum(A[i+q].reshape(len(i), 5, 5).sum(1) for q in range(5)); u = (u-u.mean(0))/u.std(0); U = np.linalg.solve(D.T@D+np.eye(192)*len(D)/100, D.T@u)[:, :3]
def maps(k): M = np.c_[U, V[:, :k-3]]; W = M@np.linalg.inv(np.linalg.cholesky(np.cov(((Z-mu)@M).T))).T; return W, ((Z[s+1]-Z[s])@W).var(0), np.linalg.lstsq(np.c_[(Z[h]-mu)@W, np.ones(h.sum())], cp[h], rcond=None)[0]
dev = np.load(OUT+"/infer.npy", allow_pickle=True).item(); B = {}
if final:
    fn = OUT+"/final_bank.npy"
    if not os.path.exists(fn):
        m = lib.load(); torch.set_num_threads(4)
        for t in dev: (o, za, zb), (st, s0, s1) = bank(m, (10, 11), t, 60, 1), bank(m, (12, 13), t, 40, 2); B[t] = za, zb, s0, s1, np.array([x[5] for x in st])
        np.save(fn, np.array(B, object), allow_pickle=True)
    B = np.load(fn, allow_pickle=True).item()
P, M, C = ({} for _ in range(3))
for t in dev:
    for k in KS:
        W, v, R = maps(k); f = lambda z: (z-mu)@W; x, y = f(dev[t][0]), f(dev[t][1]); p = 100*dev[t][3]; n0 = len(x); H_ = np.c_[x, np.ones(n0)]; Y = np.c_[y, p]; w = np.linalg.lstsq(H_, Y, rcond=None)[0]; e = Y-H_@w; cov = e.T@e/(n0-k-1); LE = np.linalg.cholesky(cov+1e-9*np.eye(k+3)); LS = np.linalg.cholesky(np.cov(x.T)); xm = x.mean(0); C[t, k] = np.trace(cov[k:, k:])
        for n in NS:
            r = np.random.default_rng(0); q = []
            for _ in range(200): X = r.normal(size=(n+1, k))@LS.T+xm; YY = np.c_[X, np.ones(n+1)]@w+r.normal(size=(n+1, k+3))@LE.T; T, ww, _ = density(X[:n], YY[:n, :k], v, v/v.min()); q.append(((np.r_[T*X[n]+np.r_[X[n], 1]@ww, 1]@R-YY[n, k:])**2).sum())
            P[t, k, n] = np.mean(q); q = []
            for rep in range(400):
                g = np.random.default_rng([rep, n])
                if final: za, zb, s0, s1, pl = B[t]; c = g.choice(len(za), n, replace=False); j = rep % 40; X, YY, x_, p_ = f(za[c]), f(zb[c]), f(s0[j]), 100*pl[j]
                else: c = g.permutation(n0)[:n+1]; X, YY, x_, p_ = x[c[:n]], y[c[:n]], x[c[n]], p[c[n]]
                T, ww, _ = density(X, YY, v, v/v.min()); q.append(((np.r_[T*x_+np.r_[x_, 1]@ww, 1]@R-p_)**2).sum())
            M[t, k, n] = np.mean(q)
    print(f"\n{t} (predicted / measured), rows n, columns k = {KS}"); [print(f"{n:4d}"+"".join(f"{P[t, k, n]:9.1f}/{M[t, k, n]:6.1f}" for k in KS), flush=True) for n in NS]
K = [(t, k, n) for t in dev for k in KS for n in NS]; lp, lm = (np.log([d[c] for c in K]).reshape(len(dev), -1) for d in (P, M)); tri = {"no n, no k: geometric mean of the theory for the task": np.repeat(lp.mean(1)[:, None], lp.shape[1], 1), "no n: noise floor at k": np.log([C[t, k] for t, k, n in K]).reshape(lp.shape), "no k: theory at k = 7": np.log([P[t, 7, n] for t, k, n in K]).reshape(lp.shape)}
md = np.median(abs(lp-lm)); best = min(np.median(abs(q-lm)) for q in tri.values()); print("\nmedian |log ratio| theory", md.round(3), {a: np.median(abs(q-lm)).round(3) for a, q in tri.items()}); cen = lambda q: (q-q.mean(1, keepdims=True)).ravel(); co = np.corrcoef(cen(lp), cen(lm))[0, 1]; print("within-task correlation over n and k", co.round(3))
reg = lambda pick: [np.log(M[t, pick(t, n), n]/min(M[t, k, n] for k in KS)) for t in dev for n in NS]; ch = np.exp(np.mean(reg(lambda t, n: min(KS, key=lambda k: P[t, k, n])))); fx = {k: np.exp(np.mean(reg(lambda t, n: k))).round(2) for k in KS}; print("error relative to the best k: theory's choice", ch.round(3), "| always the same k", fx)
print("a", md <= np.log(1.35) and md <= .7*best, "| b", co >= .8, "| c", ch <= 1.2)
