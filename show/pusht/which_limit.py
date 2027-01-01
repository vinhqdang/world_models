"""Is the limit the coordinates or the inference? Same bank as slow_tasks.py. 'labelled' coordinates use the position readout."""
import os, numpy as np, scipy.linalg as sl
src = open("slow_tasks.py").read(); exec(src[:src.index("NT, NE, N, REP")].replace("m = lib.load(); E = lambda", "E = lambda"))
pool, zp, bank = np.load(os.environ["CACHE"].replace(".npz", "_bank.npy"), allow_pickle=True); NT = 30
Yh = X@w; Yc = Y; L = w[:192]; cst = w[192]; ms, ss = Y.mean(0), Y.std(0)
def density2(x0, x1, floor, pen, targets=(0., 1.)):
    """floor: residual variance each direction has anyway; pen: relative penalty of each input direction."""
    n, k = x0.shape; A = np.c_[x0, np.ones(n)]; best = None
    for T in targets:
        for lam in 10.**np.arange(-2, 5):
            R = np.diag(np.r_[lam*pen, 1e-6]); G = np.linalg.solve(A.T@A+R, A.T); y = x1-T*x0; W_ = G@y
            e = (y-A@W_)/(1-np.einsum("ij,ji->i", A, G))[:, None]; Sg = e.T@e/n+np.diag(floor); v = np.linalg.slogdet(Sg)[1]
            if best is None or v < best[0]: best = (v, T, W_, np.linalg.inv(Sg))
    _, T, W_, P = best; return lambda a, b: np.einsum("ij,jk,ik->i", d := b-T*a-np.c_[a, np.ones(len(a))]@W_, P, d)
lab = lambda z: (z@L+cst-ms)/ss; one = np.ones
ne = ((Y-Yh)/ss)[6000:].var(0)
slow = lambda k: (lambda z: (z-mu)@V[:, :k])
A_ = {"labelled, 6": (lab, lambda a, b: density2(a, b, .03*one(6), one(6))), "labelled, 6, floor": (lab, lambda a, b: density2(a, b, ne, one(6))),
      **{f"slow {k}, graded c={c}": (slow(k), lambda a, b, k=k, c=c: density2(a, b, c*sv[:k], sv[:k]/sv[0])) for k in (10, 16, 48) for c in (.3, 1, 3)},
      **{f"slow {k}, plain": (slow(k), lambda a, b, k=k: density2(a, b, .03*one(k), one(k))) for k in (10, 16)}}
for n in (10, 20, 40):
    print(f"\n{n} pairs\n{'':24s}"+"".join(f"{t:>18s}" for t in TASKS))
    for name, (f, fit) in A_.items():
        row = []
        for t in TASKS:
            q, qe, zq, zc, ex = bank[t]; er = []
            for zs, ze in ex:
                c = fit(f(zs[:n]), f(ze[:n]))
                for i in range(NT):
                    z = f(np.r_[zp, zc[i]]); er.append(TASKS[t][1](q[i:i+1], np.r_[pool, qe[i]][c(np.repeat(f(zq[i:i+1]), len(z), 0), z).argmin()][None])[0])
            er = np.array(er); row.append(f"{100*(er<1).mean():12.0f} /{100*(er<2).mean():4.0f}")
        print(f"{name:24s}"+"".join(row), flush=True)
