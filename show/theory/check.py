"""Formulas against direct simulation."""
from formulas import *
r = np.random.default_rng(5); k, q = 6, 3; A = r.normal(size=(k, k)); S = A@A.T/k; G = r.normal(size=(q, k))*.5; E = np.diag([.3, .2, .4]); I = np.eye(q, k); B = I+G; L = np.linalg.cholesky(S); s2 = np.trace(E)
print("   n   least squares (formula, simulated)  mean change  nearest change  fixed goal")
for n in (10, 14, 20, 40):
    e = np.zeros(4); R = 20000
    for _ in range(R):
        X = r.normal(size=(n+1, k))@L.T+1; Y = X@B.T+2+r.normal(size=(n+1, q))@np.sqrt(E); x, y, X, Y = X[-1], Y[-1], X[:-1], Y[:-1]; H = np.c_[X, np.ones(n)]; w = np.linalg.lstsq(H, Y, rcond=None)[0]; j = ((X-x)**2).sum(1).argmin()
        for a, p in enumerate((np.r_[x, 1]@w, I@x+(Y-X@I.T).mean(0), I@x+Y[j]-I@X[j], Y.mean(0))): e[a] += ((p-y)**2).sum()/R
    f = least_squares(n, k, s2), mean_change(n, s2, np.trace(G@S@G.T)), nearest_change(n, S, G, s2, 40000), fixed_goal(n, s2, np.trace(B@S@B.T)); print(f"{n:4d}  "+"  ".join(f"{a:8.3f} {b:8.3f}" for a, b in zip(f, e)))
print("floor: share of the start-dependence left when noise is small, n < k: computed, (1+1/n)(1-(n-1)/k)")
for n in (2, 4, 6): print(n, round((bayes_floor(n, 7, 1e-6, 1., 4000))/1., 3), round((1+1/n)*(1-(n-1)/7), 3))
for n in (10, 20, 40): print("one output, s2 = .1, dep = 1, k = 7, n =", n, "floor", round(bayes_floor(n, 7, .1, 1.), 4), "least squares", round(least_squares(n, 7, .1), 4))
