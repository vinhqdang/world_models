"""Tasks from before and after pairs on the reacher, closed loop. usage: reach.py dev|final PART PARTS EPISODES OUT. Resumes after a stop.
Scenes: dev = seeds 1 (examples), 2 (starts); final = 11, 12. 20 pairs. Planner of the authors: 10 rounds, 300 samples, 5 blocks of 5 steps, two plans."""
from look import *; from world import *
import json
SD = 1/np.sqrt(3)       # uniform random commands
def families():
    Z, Q, A, E = data(); C, c = commanded(Z, E, A, 5); V = slow(Z, E)[1]; F = {f"slow {k}": finish(V[:, :k], Z, E) for k in (4, 6, 8, 12)}; F["full"] = np.eye(192), np.maximum(slow(Z, E)[0], 1e-3); w, U = np.linalg.eigh(np.cov(Z.T)); F["main 8"] = finish(U[:, ::-1][:, :8], Z, E); return Z.mean(0), F, c
ARMS = {"true picture": ("full", "true picture")} | {f"slow {k}": (f"slow {k}", "pairs") for k in (4, 6, 8, 12)} | {"nearest change, slow 8": ("slow 8", "nearest change"), "full latent": ("full", "pairs"), "main 8": ("main 8", "pairs")}
def run(m, q, v, g, cf, gen):
    put(q, v); d = [far(q, g)]
    for _ in range(2):
        for a in cem(m, encode(m, [look()]), cf, gen, 10).reshape(-1, 2).numpy()*SD: d.append(far(step(a), g))
    return d
def main(families, ARMS):
    mode, part, parts, n, out = sys.argv[1], *map(int, sys.argv[2:5]), sys.argv[5]; torch.set_num_threads(1); m = lib.load(); mu, F, c = families(); print("held-out squared correlation of the commands", c.round(3), flush=True); s1, s2 = (1, 2) if mode == "dev" else (11, 12); K = len(ARMS)
    fn = f"{out}/{mode}_{part}.json"; res = json.load(open(fn)) if os.path.exists(fn) else []; have = {(x["task"], x["j"]) for x in res}; assert len(res) == K*len(have); enc = lambda L: encode(m, [image(q) for q in L]).double().numpy()
    for t in tasks():
        todo = [j for j in range(part, n, parts) if (t, j) not in have]
        if not todo: continue
        ex, st = scenes(t, 60, s1), scenes(t, n, s2); za, zb = enc([x[0] for x in ex]), enc([x[2] for x in ex])
        for j in todo:
            q, v, g = st[j]; z0, z1 = enc([q, g]); pick = np.random.default_rng([j, 5]).choice(60, 20, replace=False)
            for arm, (fam, how) in ARMS.items(): W, vv = F[fam]; d = run(m, q, v, g, cost(how, z0, za[pick], zb[pick], z1, mu, W, vv), torch.Generator().manual_seed(1000*j+7)); res.append(dict(task=t, j=j, arm=arm, d=np.round(d, 4).tolist()))
            json.dump(res, open(fn+".tmp", "w")); os.replace(fn+".tmp", fn)
if __name__ == "__main__": main(families, ARMS)
