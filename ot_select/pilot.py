"""First screen of the proposal. Three questions, in this order:
1. Does the feature distance tell the source (Vietnam or Nexar) apart more easily than it tells content apart? (cross-validated linear probe, AUC)
2. Inside one source (Nexar, labelled), does each feature carry content? (5 nearest neighbours, leave one out, AUC for dark, rain, highway)
3. Across sources: the Vietnamese night clips as target, choose k Nexar clips; share of chosen clips labelled Dark or Twilight.
   Rules: random, nearest neighbours, nearest + farthest-first, facility location (what optimal transport with free weights reduces to, SPOT),
   optimal transport with uniform weights on the chosen set (greedy on the exact transport cost).
Features are standardised over both sources together; "centred" also removes each source's own mean (the cheapest answer to question 1).
usage: pilot.py FEATDIR NEXARDIR"""
import sys, glob, csv, numpy as np, ot
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
def load(pat): L = [np.load(f) for f in sorted(glob.glob(pat))]; return {k: np.concatenate([x[k] for x in L]) for k in ("z", "flow", "bright", "name")}
def dist(A, B): return ((A**2).sum(1)[:, None]+(B**2).sum(1)[None]-2*A@B.T).clip(0)
def auc_knn(D, y, k=5): np.fill_diagonal(D, np.inf); nn = np.argsort(D, 1)[:, :k]; return roc_auc_score(y, y[nn].mean(1))
def nearest(C, k): return np.argsort(C.min(0))[:k]
def nn_far(C, k, pool=3):
    cand = list(nearest(C, pool*k)); S = [cand.pop(0)]
    while len(S) < k: j = max(cand, key=lambda c: min(PD[c, s] for s in S)); cand.remove(j); S.append(j)
    return np.array(S)
def facility(C, k):
    S, best = [], np.full(len(C), np.inf)
    for _ in range(k): j = int(np.argmin(np.minimum(best[:, None], C).sum(0)+1e9*np.isin(np.arange(C.shape[1]), S))); S.append(j); best = np.minimum(best, C[:, j])
    return np.array(S)
def ot_uniform(C, k, short=60):
    """Greedy: add the clip that lowers the exact transport cost between the target (uniform) and the chosen set (uniform) the most."""
    cand = list(np.argsort(C.min(0))[:short]); S = []; a = np.full(len(C), 1/len(C))
    for _ in range(k): j = min((c for c in cand if c not in S), key=lambda c: ot.emd2(a, np.full(len(S)+1, 1/(len(S)+1)), C[:, S+[c]])); S.append(j)
    return np.array(S)
if __name__ == "__main__":
    V, N = load(sys.argv[1]+"/vn_*.npz"), load(sys.argv[1]+"/nexar_*.npz"); meta = {}
    for s in ("positive", "negative"):
        for r in csv.DictReader(open(f"{sys.argv[2]}/test-public/{s}/metadata.csv")): meta[f"test-public/{s}/{r['file_name']}"] = r
    keep = np.array([n in meta for n in N["name"]]); N = {k: v[keep] for k, v in N.items()}; M = [meta[n] for n in N["name"]]; print("Vietnam", len(V["z"]), "Nexar", len(N["z"]))
    dark = np.array([m["light_conditions"] in ("Dark", "Twilight") for m in M]); rain = np.array([m["weather"] == "Rain" for m in M]); hw = np.array([m["scene"] == "Highway" for m in M]); src = np.r_[np.ones(len(V["z"])), np.zeros(len(N["z"]))]
    def feats(centre):
        out = {}
        for k in ("z", "flow"):
            A, B = V[k].astype(float), N[k].astype(float)
            if k == "flow": A, B = np.sqrt(A), np.sqrt(B)
            if centre: A, B = A-A.mean(0), B-B.mean(0)
            al = np.r_[A, B]; sd = al.std(0)+1e-8; mu = al.mean(0); A, B = (A-mu)/sd, (B-mu)/sd; sc = np.sqrt(np.median(dist(B, B))); out[k] = (A/sc, B/sc)
        out["both"] = tuple(np.c_[out["z"][i], out["flow"][i]]/np.sqrt(2) for i in (0, 1)); return out
    F = feats(False); print("\n1. source told apart (AUC, 5-fold linear probe; 0.5 = cannot)")
    for k in F: X = np.r_[F[k]]; print(f"   {k:5s} {roc_auc_score(src, cross_val_predict(LogisticRegression(C=.01, max_iter=2000), X, src, cv=5, method='predict_proba')[:, 1]):.3f}")
    print("   brightness alone", round(roc_auc_score(src, -np.r_[V["bright"], N["bright"]]), 3))
    print("\n2. content inside Nexar (AUC of 5 nearest neighbours): dark or twilight n=%d, rain n=%d, highway n=%d" % (dark.sum(), rain.sum(), hw.sum()))
    for k in F: D = dist(F[k][1], F[k][1]); print(f"   {k:5s} dark {auc_knn(D.copy(), dark):.3f}  rain {auc_knn(D.copy(), rain):.3f}  highway {auc_knn(D.copy(), hw):.3f}")
    print("   brightness alone: dark", round(roc_auc_score(dark, -N["bright"]), 3))
    night = V["bright"] < float(sys.argv[3]) if len(sys.argv) > 3 else V["bright"] < np.percentile(V["bright"], 25); print("\n3. target: Vietnamese night clips n=%d; base rate of dark or twilight in the pool %.1f%%" % (night.sum(), 100*dark.mean()))
    for centre in (False, True):
        F = feats(centre)
        for k in F:
            C = dist(F[k][0][night], F[k][1]); PD = dist(F[k][1], F[k][1]); row = []
            for kk in (10, 20, 40):
                r = {"nearest": nearest(C, kk), "nearest + far": nn_far(C, kk), "facility": facility(C, kk), "transport": ot_uniform(C, kk)}; row.append("  ".join(f"{n} {100*dark[s].mean():3.0f}" for n, s in r.items()))
            print(f"   {'centred' if centre else 'raw    '} {k:5s} | k=10: {row[0]} | k=20: {row[1]} | k=40: {row[2]}")
