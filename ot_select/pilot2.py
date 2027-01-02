"""Second version of pilot.py. The first gave numbers that could not be trusted: Nexar cuts each event into about three nearly identical clips, and
its light label calls most night clips "Normal". Here copies are merged (one clip per event, linked when the encoder distance is below .1 of the
median) and night means mean brightness below 60 (checked by eye in both sources). usage: pilot2.py FEATDIR NEXARDIR"""
import pilot
from pilot import *
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedKFold
RULES = ("random", "nearest", "nearest + far", "facility", "transport")
def choose(rule, C, k, D, r):
    pilot.PD = D
    return r.choice(C.shape[1], k, replace=False) if rule == "random" else {"nearest": nearest, "nearest + far": nn_far, "facility": facility}[rule](C, k) if rule != "transport" else ot_uniform(C, k, short=C.shape[1])
def groups(z): X = (z-z.mean(0))/(z.std(0)+1e-8); D = dist(X, X); return connected_components(D < .1*np.median(D[np.triu_indices(len(D), 1)]))[1]
def one(d, g): i = np.unique(g, return_index=True)[1]; return {k: v[i] for k, v in d.items()}
def probe(X, y): return roc_auc_score(y, cross_val_predict(LogisticRegression(C=.01, max_iter=3000, class_weight="balanced"), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1])
def feats(V, N, centre=False):
    out = {}
    for k in ("z", "flow"):
        A, B = V[k].astype(float), N[k].astype(float)
        if k == "flow": A, B = np.sqrt(A), np.sqrt(B)
        if centre: A, B = A-A.mean(0), B-B.mean(0)
        al = np.r_[A, B]; mu, sd = al.mean(0), al.std(0)+1e-8; A, B = (A-mu)/sd, (B-mu)/sd; s = np.sqrt(np.median(dist(B, B))); out[k] = (A/s, B/s)
    out["both"] = tuple(np.c_[out["z"][i], out["flow"][i]]/np.sqrt(2) for i in (0, 1)); return out
if __name__ == "__main__":
    V, N = load(sys.argv[1]+"/vn_*.npz"), load(sys.argv[1]+"/nexar_*.npz"); meta = {}
    for s in ("positive", "negative"):
        for r in csv.DictReader(open(f"{sys.argv[2]}/test-public/{s}/metadata.csv")): meta[f"test-public/{s}/{r['file_name']}"] = r
    q = np.array([n in meta for n in N["name"]]); N = {k: v[q] for k, v in N.items()}; g, gv = groups(N["z"]), groups(V["z"]); print(f"Nexar {len(g)} clips, {g.max()+1} events, largest group {np.bincount(g).max()}; Vietnam {len(gv)} clips, {gv.max()+1} groups, largest {np.bincount(gv).max()}")
    Nall, N, V = N, one(N, g), one(V, gv); M = [meta[n] for n in N["name"]]; nV, nN = V["bright"] < 60, N["bright"] < 60; rain = np.array([m["weather"] == "Rain" for m in M]); hw = np.array([m["scene"] == "Highway" for m in M]); print("night: Vietnam", nV.sum(), "of", len(nV), "| Nexar", nN.sum(), "of", len(nN), "| rain", rain.sum(), "highway", hw.sum())
    F = feats(V, N); src = np.r_[np.ones(len(nV)), np.zeros(len(nN))]; dn = np.r_[nV, nN]
    print("\n1. linear probe, AUC: source (all), source (day clips only), and inside Nexar: night, rain, highway")
    for k in F: X = np.r_[F[k]]; print(f"   {k:5s} {probe(X, src):.3f}  {probe(X[~dn], src[~dn]):.3f} |  {probe(F[k][1], nN):.3f}  {probe(F[k][1], rain):.3f}  {probe(F[k][1], hw):.3f}")
    print("\n2. nearest neighbour over both sources: share from the same source (chance %.2f); share with the same night/day among other-source neighbours" % ((src.mean()**2)+(1-src.mean())**2))
    for k in F:
        for c in (False, True): X = np.r_[feats(V, N, c)[k]]; D = dist(X, X); np.fill_diagonal(D, np.inf); nn = D.argmin(1); D[src[:, None] == src[None]] = np.inf; o = D.argmin(1); print(f"   {k:5s} {'centred' if c else 'raw    '} same source {(src[nn] == src).mean():.2f}   night clips matched to night across {(dn[o][dn]).mean():.2f}, day to day {(~dn[o][~dn]).mean():.2f}")
    R = np.random.default_rng(0)
    print("\n3. inside Nexar (no change of source): target 15 clips of a kind, pool the rest, choose 20; percent of the kind, mean (sd) of 20 splits")
    for nm, y in (("night", nN), ("rain", rain), ("highway", hw)):
        for k in F:
            X = F[k][1]; P = {r: [] for r in RULES}; base = []
            for rep in range(20):
                m = min(15, y.sum()//2); t = R.choice(np.where(y)[0], m, replace=False); p = np.setdiff1d(np.arange(len(y)), t); C, D = dist(X[t], X[p]), dist(X[p], X[p]); base.append(100*y[p].mean())
                for r in RULES: P[r].append(100*y[p][choose(r, C, 20, D, R)].mean())
            print(f"   {nm:8s}{k:5s} pool {np.mean(base):3.0f} | "+"  ".join(f"{r} {np.mean(v):3.0f} ({np.std(v):2.0f})" for r, v in P.items()), flush=True)
    print("\n4. across sources, choose 20: target half the Vietnamese night clips (want 100), and half the night clips plus as many day clips (want 50); percent night, mean (sd) of 20 draws")
    for c in (False, True):
        F = feats(V, N, c)
        for k in F:
            for nm in ("night", "mixed"):
                P = {r: [] for r in RULES}; D = dist(F[k][1], F[k][1]); h = nV.sum()//2
                for rep in range(20):
                    t = R.choice(np.where(nV)[0], h, replace=False); t = t if nm == "night" else np.r_[t, R.choice(np.where(~nV)[0], h, replace=False)]; C = dist(F[k][0][t], F[k][1])
                    for r in RULES: P[r].append(100*nN[choose(r, C, 20, D, R)].mean())
                print(f"   {'centred' if c else 'raw    '} {k:5s}{nm:6s}| "+"  ".join(f"{r} {np.mean(v):3.0f} ({np.std(v):2.0f})" for r, v in P.items()), flush=True)
    F = feats(V, Nall); C, D = dist(F["z"][0][nV], F["z"][1]), dist(F["z"][1], F["z"][1]); print("\n5. copies left in the pool: distinct events among 20 chosen clips:", {r: len(np.unique(g[choose(r, C, 20, D, R)])) for r in RULES})
