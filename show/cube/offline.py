"""Ideal search with all rivals in the same coordinates. usage: offline.py [final]. Development: bank of infer.py, 40 draws of examples.
final: fresh scenes of closed.py, 40 starts per task, own examples for each."""
from closed import *
mu, W, v, _ = coordinates(); Z = np.load(OUT+"/video_z.npy"); L = [np.load(f"{G.V}/plan{k}.npz") for k in range(6)]; a = G.M.joint("object_joint_0").qposadr[0]; cp = np.concatenate([x["q"] for x in L])[:, a:a+3]; B = np.load(OUT+"/infer.npy", allow_pickle=True).item()
final = len(sys.argv) > 1; RIV = ("pairs", "pairs, main directions", "fixed ridge", "change", "nearest change", "goal set", "one goal image")
if final: m = lib.load(); B = {t: (bank(m, (10, 11), t, 60, 1), bank(m, (12, 13), t, 40, 2)) for t in tasks()}
for n in (5, 10, 20, 40):
    for arm in RIV:
        av = []
        for t, x_ in B.items():
            er = []
            if final:
                (_, za, zb), (st, s0, s1) = x_
                for j in range(40): tr = np.random.default_rng([j, 5]).choice(len(za), n, replace=False); c = cost(arm, s0[j], za[tr], zb[tr], None, mu, W, v)(torch.tensor(np.r_[Z, s1[j:j+1]]).float()).argmin().item(); er.append(np.linalg.norm(np.r_[cp, st[j][5][None]][c]-st[j][5]))
                av.append((100*(np.array(er) < .04).mean(), 100*np.median(er))); continue
            z0, z1, c0, c1 = x_
            for rep in range(40):
                pm = np.random.default_rng(rep).permutation(80); tr = pm[:n]
                for j in pm[40:44]: c = cost(arm, z0[j], z0[tr], z1[tr], None, mu, W, v)(torch.tensor(np.r_[Z, z1[j:j+1]]).float()).argmin().item(); er.append(np.linalg.norm(np.r_[cp, c1[j:j+1]][c]-c1[j]))
            av.append((100*(np.array(er) < .04).mean(), 100*np.median(er)))
        print(f"{n:3d} pairs {arm:24s}"+"".join(f"{x:8.0f} |{y:5.1f}" for x, y in av)+f"  mean {np.mean([x for x, _ in av]):5.1f}", flush=True)
