"""Check the two worlds of Figure 1 (rotation example, Example 2 of the manuscript).

World A: G_A(a) = I + a J.   World B: G_B(a) = I - a J.   d = r = 2, N = 0, mean zero.
Both have the factual law y(a) ~ N(0, (1 + a^2) I) for every command a.
They differ only in the sign of the skew part of the cross-action kernel.

Run: python3 paper_ml/check_fig1.py
"""
import numpy as np

J = np.array([[0.0, -1.0], [1.0, 0.0]])
I = np.eye(2)
G = {"A": lambda a: I + a * J, "B": lambda a: I - a * J}
a, ap = -0.5, 0.5                       # executed and query command

# 1. factual second moments, exact, on a grid of commands
grid = np.linspace(-2, 2, 81)
dev = max(np.abs(G["A"](x) @ G["A"](x).T - G["B"](x) @ G["B"](x).T).max() for x in grid)
dev_ref = max(np.abs(G["A"](x) @ G["A"](x).T - (1 + x * x) * I).max() for x in grid)
print(f"max |M_A(a) - M_B(a)| over 81 commands in [-2,2]: {dev:.2e}")
print(f"max |M_A(a) - (1+a^2) I|:                         {dev_ref:.2e}")
print(f"M(a) at a = {a}: (1+a^2) = {1 + a * a:.4f} times I")

# 2. cross-kernels K(a',a) = G(a') G(a)^T and the rule L = K M^{-1} (BLUP) in each world
M = (1 + a * a) * I
L = {}
for w in "AB":
    K = G[w](ap) @ G[w](a).T
    L[w] = K @ np.linalg.inv(M)
    print(f"world {w}: K(a',a) =\n{np.round(K, 4)}\n          L = K M^-1 =\n{np.round(L[w], 4)}")
Ks = 0.5 * ((G["A"](ap) @ G["A"](a).T) + (G["B"](ap) @ G["B"](a).T))
print("symmetric part of the kernel identical in both worlds:",
      np.allclose(0.5 * (G["A"](ap) @ G["A"](a).T + (G["A"](ap) @ G["A"](a).T).T),
                  0.5 * (G["B"](ap) @ G["B"](a).T + (G["B"](ap) @ G["B"](a).T).T)))
Lsym = np.linalg.solve(M, Ks) if np.allclose(Ks @ M, M @ Ks) else None
Lsym = Ks @ np.linalg.inv(M)

# 3. counterfactual prediction for the observed residual rho = (1, 0)
rho = np.array([1.0, 0.0])
pred = {"A": L["A"] @ rho, "B": L["B"] @ rho, "symmetric": Lsym @ rho, "reuse": rho}
for k, v in pred.items():
    print(f"prediction of y(a') for rho = (1, 0), {k:9s}: ({v[0]:+.3f}, {v[1]:+.3f})")
print(f"distance between the predictions of worlds A and B: {np.linalg.norm(pred['A'] - pred['B']):.3f}")
ang = np.degrees(np.arctan2(pred["A"][1], pred["A"][0]))
print(f"rotation angle of the counterfactual relative to rho: +-{ang:.2f} degrees, length {np.linalg.norm(pred['A']):.3f}")

# 4. risks E||y(a') - L rho||^2 in world A (world B is the mirror image); exact formula
def risk(Lm, w):
    D = G[w](ap) - Lm @ G[w](a)
    return float(np.trace(D @ D.T))
print("risk in the true world A (units of the disturbance variance, N = 0):")
for name, Lm in [("oracle (BLUP of A)", L["A"]), ("symmetric rule", Lsym), ("reuse", I), ("blind", 0 * I), ("BLUP of the wrong world B", L["B"])]:
    print(f"  {name:28s} {risk(Lm, 'A'):.3f}   (in world B: {risk(Lm, 'B'):.3f})")

# 5. Monte Carlo: same factual law, different counterfactual regression
rng = np.random.default_rng(0)
n = 400000
xi = rng.standard_normal((n, 2))
for w in "AB":
    y = xi @ G[w](a).T
    yp = xi @ G[w](ap).T
    cov = np.cov(y.T)
    slope = np.linalg.lstsq(y, yp, rcond=None)[0].T          # E[y(a')|y(a)] = slope y(a)
    print(f"world {w}: sample cov of y(a)=\n{np.round(cov, 3)}\n         regression of y(a') on y(a)=\n{np.round(slope, 3)}")
# two-sample test of the factual law along a few directions
from itertools import product
yA = xi @ G["A"](a).T
xiB = rng.standard_normal((n, 2))
yB = xiB @ G["B"](a).T
for th in (0, 45, 90):
    u = np.array([np.cos(np.radians(th)), np.sin(np.radians(th))])
    pa, pb = yA @ u, yB @ u
    print(f"direction {th:3d} deg: sd A {pa.std():.3f}, sd B {pb.std():.3f}, quantiles(5,50,95) A {np.round(np.percentile(pa,[5,50,95]),3)} B {np.round(np.percentile(pb,[5,50,95]),3)}")
