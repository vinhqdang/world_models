"""When is the task done? The cost fitted from the pairs has its own scale (a squared distance in units of the leave-one-out error),
so it can say "stop". This logs, at every step of the usual closed loop (two plans, 50 steps), the cost of the current image and the
true distance to the goal. In this world a zero command leaves the dot in place, so "stop at the first step with cost below a bar"
is read off the log exactly. Usage: stop.py PART PARTS STARTS SEED_EXAMPLES SEED_STARTS OUT"""
import two
from two import *
KEEP = int(os.environ.get("KEEP", 5))
ARMS = {"commanded + 4 slow": ("commanded + 4 slow", "pairs"), "commanded": ("commanded", "pairs"), "true picture": ("full latent", "true picture")}
if __name__ == "__main__":
    part, parts, E, s1, s2 = map(int, sys.argv[1:6]); fn = f"{sys.argv[6]}/stop_{part}.json"; m = lib.load(); mu, F, (am, sd), *_ = coordinates()
    res = json.load(open(fn)) if os.path.exists(fn) else []; res = res[:len(res)//len(ARMS)*len(ARMS)]; have = {(x["task"], x["j"]) for x in res}
    enc = lambda ps: encode(m, [image(p) for p in ps]).double().numpy()
    for t in tasks():
        ex, st = scenes(t, 60, s1), scenes(t, E, s2); za, zb, z0, z1 = enc(ex[:, 0]), enc(ex[:, 1]), enc(st[:, 0]), enc(st[:, 1])
        for j in range(part, E, parts):
            if (t, j) in have: continue
            pick = np.random.default_rng([j, 5]).choice(60, 20, replace=False)
            for arm, (fam, how) in ARMS.items():
                W, v = F[fam]; cf = cost(how, z0[j], za[pick], zb[pick], z1[j], mu, W, v); gen = torch.Generator().manual_seed(1000*j+7); e.agent_position = torch.tensor(st[j, 0], dtype=torch.float32)
                z = encode(m, [e.render()]); d, c = [float(np.linalg.norm(st[j, 0]-st[j, 1]))], [float(cf(z))]
                for _ in range(2*5//KEEP):   # KEEP blocks of each plan are executed: 5 = as before, 1 = a new plan after every block
                    for x in cem(m, z, cf, gen, 10)[:KEEP].reshape(-1, 2).numpy()*sd+am:
                        e.step(np.clip(x, -1, 1)); z = encode(m, [e.render()]); d.append(float(np.linalg.norm(e.agent_position.numpy()-st[j, 1]))); c.append(float(cf(z)))
                res.append(dict(task=t, j=j, arm=arm, d=d, c=c))
            json.dump(res, open(fn, "w"))
