"""Expected squared error of the predicted end, for a new start, from n pairs. Model: x ~ N(m, S) in k coordinates, y = B x + b + e, e ~ N(0, Sig).
s2 = tr Sig (over the scored outputs), dep = tr(G S G') with G = B - I: how much the wanted change depends on the start.
All totals include s2, the noise of the new pair itself."""
import numpy as np
def fixed_goal(n, s2, spread): return (1+1/n)*(s2+spread)                       # goal set mean; spread = tr(B S B')
def mean_change(n, s2, dep): return (1+1/n)*(s2+dep)
def least_squares(n, k, s2): return s2*(n+1)*(n-2)/(n*(n-k-2)) if n > k+2 else np.inf
def nearest_change(n, S, G, s2, reps=4000, seed=0):
    r = np.random.default_rng(seed); k = len(S); L = np.linalg.cholesky(S); x = r.normal(size=(reps, k))@L.T; X = r.normal(size=(reps, n, k))@L.T
    d = X-x[:, None]; j = (d**2).sum(2).argmin(1); return 2*s2+((d[np.arange(reps), j]@G.T)**2).sum(1).mean()
def bayes_floor(n, k, s2, dep, reps=2000, seed=0):
    """Tasks drawn with G isotropic (S = I, per output variance tau2 per coordinate, flat prior on b). No method does better on average; ridge with penalty s2/tau2 attains it.
    s2 and dep for one output."""
    r = np.random.default_rng(seed); t2 = dep/k; v = 0.
    for _ in range(reps): X = r.normal(size=(n, k)); m = X.mean(0); C = X-m; x = r.normal(size=k)-m; v += x@np.linalg.solve(C.T@C/s2+np.eye(k)/t2, x)
    return s2*(1+1/n)+v/reps
