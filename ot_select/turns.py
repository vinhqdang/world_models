"""The missing simple rival: each target clip in turn takes its nearest clip not yet taken ("in turn"; TAROT selects in such rounds).
Target: 12 Vietnamese clips, a share of them night; 20 chosen from Nexar events. Wanted: percent night equal to the share in the target.
usage: turns.py FEATDIR"""
from pilot2 import *
def in_turn(C, k, r):
    S, C = [], C.copy()
    while len(S) < k:
        for i in r.permutation(len(C)):
            if len(S) < k: j = int(C[i].argmin()); S.append(j); C[:, j] = np.inf
    return np.array(S)
V, N = load(sys.argv[1]+"/vn_*.npz"), load(sys.argv[1]+"/nexar_*.npz"); N, V = one(N, groups(N["z"])), one(V, groups(V["z"])); nV, nN = V["bright"] < 60, N["bright"] < 60; R = np.random.default_rng(1)
for c in (False, True):
    F = feats(V, N, c)
    for k in ("z", "both"):
        D = dist(F[k][1], F[k][1])
        for h in (3, 6, 9):
            P = {r: [] for r in ("nearest", "nearest + far", "in turn", "transport")}; Q = {r: [] for r in P}
            for rep in range(20):
                t = np.r_[R.choice(np.where(nV)[0], h, replace=False), R.choice(np.where(~nV)[0], 12-h, replace=False)]; C = dist(F[k][0][t], F[k][1]); a = np.full(12, 1/12)
                for r in P: s = in_turn(C, 20, R) if r == "in turn" else choose(r, C, 20, D, R); P[r].append(100*nN[s].mean()); Q[r].append(ot.emd2(a, np.full(20, .05), C[:, s]))
            print(f"{'centred' if c else 'raw    '} {k:5s} want {100*h/12:3.0f} | "+"  ".join(f"{r} {np.mean(P[r]):3.0f}, off by {np.mean(np.abs(np.array(P[r])-100*h/12)):2.0f}, cost {np.mean(Q[r]):.3f}" for r in P), flush=True)
