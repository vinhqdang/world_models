"""Two-room world of the LeWM authors (released checkpoint quentinll/lewm-tworooms, frozen). A dot moves in two rooms joined by a door.
usage: two.py video PART EPISODES | encode | dev
Video: the authors' scripted controller walking to random targets, one frame per block of 5 steps. Positions are saved for scoring only."""
import sys, json, zlib, glob
from core import *
from stable_worldmodel.envs.two_room.env import TwoRoomEnv
from stable_worldmodel.envs.two_room.expert_policy import ExpertPolicy
OUT = os.environ["CACHE"]; DOOR = np.array([112., 49.]); R = 16.
e = TwoRoomEnv(); e.reset(seed=0)
def image(p): e.agent_position = torch.tensor(np.asarray(p), dtype=torch.float32); return e.render().copy()
ok = lambda p: (24 <= p[0] <= 97 or 127 <= p[0] <= 200) and 24 <= p[1] <= 200
def tasks():
    return {"down 40": lambda p: np.array([0, 40.]), "left 25": lambda p: np.array([-25., 0]), "to middle row": lambda p: np.array([0, 112-p[1]]),
            "mirror": lambda p: np.array([0, 223-2*p[1]]), "halfway to door": lambda p: (DOOR-p)/2}
def fits(t, p): d = tasks()[t](p); q = p+d; return ok(p) and ok(q) and (p[0] < 112) == (q[0] < 112) and 20 <= np.linalg.norm(d) <= 120
def scenes(t, n, seed):
    r = np.random.default_rng([seed, zlib.crc32(t.encode())]); out = []
    while len(out) < n:
        p = r.uniform(24, 200, 2)
        if fits(t, p): out.append((p, p+tasks()[t](p)))
    return np.array(out)
def load_video(parts):
    L = [np.load(f"{OUT}/video{k}.npz") for k in parts]; return (np.concatenate([x[c]+(1000*k if c == "e" else 0) for k, x in zip(parts, L)]) for c in "eap")
def coordinates(parts=(0, 1, 2, 3)):
    EP, A, P = load_video(parts); Z = np.concatenate([np.load(f"{OUT}/video{k}_z.npy") for k in parts]); mu = Z.mean(0); C, c = commanded(Z, EP, A, 5); V = slow(Z, EP)[1]; k = C.shape[1]
    F = {"commanded": C, "commanded + 4 slow": np.c_[C, V[:, :4]], "slow only": V[:, :k+4]}; F = {a: finish(M, Z, EP) for a, M in F.items()}; w_, Q_ = np.linalg.eigh(np.cov(Z.T)); F["main directions"] = finish(Q_[:, ::-1][:, :k+4], Z, EP); F["full latent"] = np.eye(Z.shape[1]), np.maximum(slow(Z, EP)[0], 1e-3)
    X = np.c_[Z-mu, np.ones(len(Z))]; F["labelled place"] = np.linalg.solve(X.T@X+np.eye(X.shape[1]), X.T@P)[:-1], np.full(2, 1e-4); st = np.load(OUT+"/stats.npy"); return mu, F, (st[:2], st[2]), c, Z, EP, A, P
if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "video":
        part, E = int(sys.argv[2]), int(sys.argv[3]); r = np.random.default_rng(9000+part); pol = ExpertPolicy(); pol.set_env(e); F, A, P, EP = [], [], [], []
        for ep in range(E):
            e.reset(seed=int(r.integers(1 << 30)))
            for b in range(20):
                F.append(e.render().copy()); P.append(e.agent_position.numpy().copy()); a = []
                for _ in range(5):
                    if np.linalg.norm(e.agent_position.numpy()-e.target_position.numpy()) < 10: e.target_position = torch.tensor(r.uniform(24, 200, 2), dtype=torch.float32)
                    x = pol.get_action({"state": e.agent_position.numpy(), "goal_state": e.target_position.numpy()}); e.step(x); a.append(x)
                A.append(np.concatenate(a)); EP.append(ep)
        np.savez_compressed(f"{OUT}/video{part}.npz", f=np.array(F), a=np.array(A), p=np.array(P), e=np.array(EP)); print("frames", len(F))
    if sys.argv[1] == "encode":
        m = lib.load()
        for f in sorted(glob.glob(OUT+"/video*.npz")):
            if not os.path.exists(f[:-4]+"_z.npy"): np.save(f[:-4]+"_z.npy", encode(m, np.load(f)["f"]).double().numpy())
        # the action scale used in training is not released with the checkpoint: fitted on video 0 by the model's own one-step error, no labels
        EP, A, P = load_video((0,)); Z = torch.tensor(np.load(OUT+"/video0_z.npy")).float(); i = np.where(EP[1:] == EP[:-1])[0][::2]; ch = ((Z[i+1]-Z[i])**2).sum(1).mean(); A3 = A.reshape(len(A), 5, 2)
        f = lambda am, sd: (((roll(m, Z[i], torch.tensor((A3-am)/sd).float().reshape(len(A), 1, 10)[i])[:, 0]-Z[i+1])**2).sum(1).mean()/ch).item()
        best = min((f(np.array([mx, my]), sd), mx, my, sd) for sd in (.84, .86, .88, .9, .92) for mx in (-.03, 0, .03) for my in (-.09, -.06, -.03, 0, .03)); np.save(OUT+"/stats.npy", np.array(best[1:])); print("one-step error / change, mean x, mean y, std", np.round(best, 4))
    if sys.argv[1] == "dev":
        m = lib.load(); mu, F, st, c, Z, EP, A, P = coordinates(); print("held-out squared correlation", c.round(3), "| frames", len(Z)); fn = OUT+"/dev_bank.npy"
        for nm, (W, v) in F.items(): X = np.c_[(Z-mu)@W, np.ones(len(Z))]; tr = EP % 4 > 0; w = np.linalg.lstsq(X[tr], P[tr], rcond=None)[0]; print(f"{nm:20s} k {W.shape[1]:3d} place read on held-out episodes, rms px", np.sqrt(((X[~tr]@w-P[~tr])**2).mean(0)).round(1))
        if not os.path.exists(fn): B = {t: (lambda s: (encode(m, [image(p) for p in s[:, 0]]).double().numpy(), encode(m, [image(p) for p in s[:, 1]]).double().numpy(), s))(scenes(t, 80, 1)) for t in tasks()}; np.save(fn, np.array(B, object), allow_pickle=True)
        B = np.load(fn, allow_pickle=True).item()
        kc = F["commanded"][0].shape[1]; N = [int(x) for x in sys.argv[2:]] or [5, 10, 20]
        for n in N:
            for nm, arm, keep in [(f, a, None) for f in ("commanded", "commanded + 4 slow", "slow only") for a in ("pairs", "change", "nearest change", "goal set")]+[("commanded + 4 slow", "pairs", kc)]+[(f, "pairs", None) for f in ("main directions", "full latent", "labelled place")]:
                W, v = F[nm]; f = (Z-mu)@W; av = []; used = []
                for t, (z0, z1, s) in B.items():
                    a0, a1 = (z0-mu)@W, (z1-mu)@W; er = []
                    for rep in range(20):
                        pm = np.random.default_rng(rep).permutation(80); tr = pm[:n]; g, C, sel = fit(arm, a0[tr], a1[tr], v, keep); used.append(len(sel))
                        for j in pm[40:44]: d = np.r_[f, a1[j:j+1]][:, sel]-g(a0[j]); q = ((d@C)*d).sum(1).argmin(); er.append(np.linalg.norm((P[q] if q < len(P) else s[j, 1])-s[j, 1]))
                    av.append((100*(np.array(er) < R).mean(), np.median(er)))
                print(f"{n:3d} pairs {nm+(', chosen' if keep else ''):28s}{arm:16s}"+"".join(f"{x:6.0f} |{y:5.0f}" for x, y in av)+f"  mean {np.mean([x for x, _ in av]):5.1f}  used {np.mean(used):.1f}", flush=True)
    if sys.argv[1] in ("closed", "final"):
        # usage: two.py closed|final PART PARTS EPISODES OUTDIR. 20 pairs. Scenes: closed = seeds 11 (examples), 12 (starts); final = 21, 22.
        mode, part, parts, E, out = sys.argv[1], *map(int, sys.argv[2:5]), sys.argv[5]; m = lib.load(); mu, F, (am, sd), c, Z, EP, A, P = coordinates(); kc = F["commanded"][0].shape[1]; s1, s2 = (11, 12) if mode == "closed" else (21, 22); fn = f"{out}/{mode}_{part}.json"; res = json.load(open(fn)) if os.path.exists(fn) else []; res = res[:len(res)//11*11]; have = {(x["task"], x["j"]) for x in res}   # resumes: every run is seeded
        ARMS = {"true picture": ("full latent", "true picture", None), "chosen": ("commanded + 4 slow", "pairs", kc), "commanded": ("commanded", "pairs", None), "commanded + 4 slow": ("commanded + 4 slow", "pairs", None), "slow only": ("slow only", "pairs", None),
                "nearest change": ("commanded + 4 slow", "nearest change", None), "nearest change, slow only": ("slow only", "nearest change", None), "change": ("commanded", "change", None), "one goal image": ("full latent", "one goal image", None),
                "full latent": ("full latent", "pairs", None), "labelled place": ("labelled place", "pairs", None)}
        enc = lambda ps: encode(m, [image(p) for p in ps]).double().numpy()
        for t in tasks():
            ex, st = scenes(t, 60, s1), scenes(t, E, s2); za, zb, z0, z1 = enc(ex[:, 0]), enc(ex[:, 1]), enc(st[:, 0]), enc(st[:, 1])
            for j in range(part, E, parts):
                if (t, j) in have: continue
                pick = np.random.default_rng([j, 5]).choice(60, 20, replace=False)
                for arm, (fam, how, keep) in ARMS.items():
                    W, v = F[fam]; cf = cost(how, z0[j], za[pick], zb[pick], z1[j], mu, W, v, keep); gen = torch.Generator().manual_seed(1000*j+7); e.agent_position = torch.tensor(st[j, 0], dtype=torch.float32); d = [np.linalg.norm(st[j, 0]-st[j, 1])]
                    for _ in range(2):
                        for x in cem(m, encode(m, [e.render()]), cf, gen, 10).reshape(-1, 2).numpy()*sd+am: e.step(np.clip(x, -1, 1)); d.append(float(np.linalg.norm(e.agent_position.numpy()-st[j, 1])))
                    res.append(dict(task=t, j=j, arm=arm, ever=min(d), end=d[-1], start=d[0]))
                json.dump(res, open(fn, "w"))
