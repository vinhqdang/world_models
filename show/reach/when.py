"""When does fitting a map beat copying the nearest change? Reacher, development scenes, no planning: squared error of the predicted end, read as
elbow and tip place (cm^2) from the coordinates. usage: when.py"""
from reach import *
if __name__ == "__main__":
    torch.set_num_threads(1); m = lib.load(); mu, F, c = families(); Z, Q, A, E = data(); fn = OUT+"/when_bank.npy"
    if not os.path.exists(fn): np.save(fn, np.array({t: (lambda s: tuple(encode(m, [image(x[i]) for x in s]).double().numpy() for i in (0, 2))+(np.array([points(x[2]) for x in s]),))(scenes(t, 100, 3)) for t in tasks()}, object), allow_pickle=True)
    B = np.load(fn, allow_pickle=True).item(); P = 100*np.array([points(q) for q in Q])
    for nm in ("slow 4", "slow 8", "slow 12"):
        W, v = F[nm]; X = np.c_[(Z-mu)@W, np.ones(len(Z))]; R = np.linalg.lstsq(X, P, rcond=None)[0]; print(nm, "place read, rms cm", np.sqrt(((X@R-P)**2).mean(0)).round(2))
        for n in (5, 10, 20, 40):
            row = []
            for t, (z0, z1, p1) in B.items():
                a, b = (z0-mu)@W, (z1-mu)@W; er = {k: [] for k in ("pairs", "nearest change", "change")}
                for rep in range(60):
                    pm = np.random.default_rng(rep).permutation(100); tr = pm[:n]
                    for how in er:
                        g, _, _ = fit(how, a[tr], b[tr], v)
                        for j in pm[60:70]: er[how].append((((np.r_[g(a[j]), 1]-np.r_[b[j], 1])@R)**2).sum())
                row.append([np.mean(er[k]) for k in er])
            row = np.array(row); print(f"{nm:8s} n {n:2d} error pairs / nearest / mean change per task (cm^2):", "  ".join("%.0f/%.0f/%.0f" % tuple(x) for x in row), "| pairs over nearest, geometric mean %.2f" % np.exp(np.log(row[:, 0]/row[:, 1]).mean()), flush=True)
