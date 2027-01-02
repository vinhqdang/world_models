"""After the rules: same differences, resampling whole video episodes (40 frames each) instead of scenes. usage: cluster4.py FOLDER"""
from closed import *
import glob, json
n = 60; R = [x for f in glob.glob(sys.argv[1]+"/final_*.json") for x in json.load(open(f))]; D = {(x["arm"], x["task"], x["j"]): x for x in R}; L = [np.load(f"{G.V}/plan{k}.npz") for k in (20, 21, 22, 23)]; assert all(len(x["q"]) == 1040 for x in L)
Q = np.concatenate([x["q"] for x in L]); a = G.M.joint("object_joint_0").qposadr[0]; T = list(tasks()); E = []
for t in T:  # same order as bank()
    o = [i for i in np.random.default_rng([2, zlib.crc32(t.encode())]).permutation(len(Q)) if G.held(Q[i]) and fits(t, Q[i, a:a+3])][:n]; E.append(np.array(o)//40)
E = np.array(E); print("episodes used, per task", [len(set(e)) for e in E], "in all", len(np.unique(E))); r = np.random.default_rng(0); N = np.array([np.bincount(r.integers(104, size=104), minlength=104) for _ in range(4000)]); w = N[:, E]
g = lambda arm, k: np.array([[D[arm, t, j][k] <= .04 for j in range(n)] for t in T])*100.
for x, y in (("ours", "predictable 16"), ("slow only", "predictable 16"), ("ours", "nearest change"), ("ours", "slow only"), ("ours", "true picture")):
    for k in ("end", "ever"): d = g(x, k)-g(y, k); b = ((w*d).sum(2)/w.sum(2)).mean(1); print(f"{x} - {y} {k} {d.mean():.1f} [{np.percentile(b, 2.5):.1f}, {np.percentile(b, 97.5):.1f}]")
