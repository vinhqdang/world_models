"""Learn from tasks taught before. Every old task is only before and after images. A projection, a penalty and a prior map are fitted
so that the ridge cost of n examples ranks the true end of a new scene first among other ends. Test: the bank of slow_tasks.py.
Written before any result: go on only if, with 10 pairs, the mean over shift, turn, mirror, to agent, shift any angle is at least
30 (labelled coordinates give about 29, slow directions about 11 to 14, one goal image about 1)."""
import os, numpy as np, torch
src = open("which_limit.py").read(); exec(src[:src.index("A_ = {")]); torch.set_num_threads(4); rt = np.random.default_rng(77)
def task():
    """Random old task: block place = fixed, or start plus a shift, or a random mix of starts; angle free, fixed or turned."""
    kind, turn, c, dt = rt.integers(3), rt.integers(3), rt.uniform(120, 392, 2), rt.uniform(0, TAU); sh = rt.uniform(-130, 130, 2); M = rt.uniform(-1, 1, 2)
    def f(s, q):
        q = q.copy()
        if kind == 0: q[2:4] = c
        elif kind == 1: q[2:4] = s[2:4]+sh
        else: q[2:4] = 256+M[0]*(s[2:4]-256)+M[1]*(s[:2]-256)+sh/3
        if turn == 1: q[4] = dt % TAU
        elif turn == 2: q[4] = (s[4]+dt) % TAU
        return q
    return f
def pairs(f, n):
    a, b = [], []
    while len(a) < n:
        s = draw(1)[0]
        for _ in range(20):
            q = f(s, np.r_[r.uniform(50, 462, 2), r.uniform(80, 432, 2), r.uniform(0, TAU)])
            if np.all(q[:4] > 30) and np.all(q[:4] < 482) and lib.ok(q): a.append(s); b.append(q); break
    return np.array(a), np.array(b)
NT_, NP = 150, 30; fn = os.environ["CACHE"].replace(".npz", "_taught.npz")
if os.path.exists(fn): ta, tb = (np.load(fn)[q] for q in "ab")
else:
    ps = [pairs(task(), NP) for _ in range(NT_)]; ta, tb = (E(np.concatenate([p[i] for p in ps])).reshape(NT_, NP, -1) for i in (0, 1)); np.savez(fn, a=ta, b=tb)
W0 = torch.tensor(V).float(); to = lambda z: torch.tensor((z-mu)@V).float()           # slow coordinates, all 192
Ta, Tb, Zp, Zpool = to(ta), to(tb), to(Z), to(zp)
class Prior(torch.nn.Module):
    def __init__(s, k):
        super().__init__(); s.B = torch.nn.Parameter(torch.eye(192)[:, :k]*1.); s.T = torch.nn.Parameter(torch.zeros(k, k)); s.lp = torch.nn.Parameter(torch.zeros(k)); s.lf = torch.nn.Parameter(torch.full((k,), -3.)); s.nu = torch.nn.Parameter(torch.tensor(1.))
    def cost(s, a, b, q, c):
        """a, b (m, n, 192) examples; q (m, j, 192) new starts; c (m, j, C, 192) ends -> (m, j, C)."""
        a, b, q, c = a@s.B, b@s.B, q@s.B, c@s.B; n = a.shape[1]; on = lambda x: torch.cat([x, torch.ones_like(x[..., :1])], -1)
        A = on(a); R = torch.diag(torch.cat([s.lp.exp(), torch.tensor([1e-3])])); G = torch.linalg.solve(A.mT@A+R, A.mT); y = b-a@s.T; W = G@y
        e = (y-A@W)/(1-torch.einsum("mij,mji->mi", A, G)).clamp_min(.05)[..., None]
        L = torch.linalg.cholesky((e.mT@e+s.nu.exp()*torch.diag(s.lf.exp()))/(n+s.nu.exp())+1e-5*torch.eye(e.shape[-1]))
        d = c-(q@s.T+on(q)@W)[:, :, None]; m, j, C, k = d.shape
        return torch.linalg.solve_triangular(L, d.reshape(m, -1, k).mT, upper=False).pow(2).sum(1).reshape(m, j, C)
def train(k, ntask, steps=1500):
    torch.manual_seed(0); p = Prior(k); o = torch.optim.Adam([{"params": [p.B, p.T], "lr": 3e-3}, {"params": [p.lp, p.lf, p.nu], "lr": 2e-2}]); sch = torch.optim.lr_scheduler.CosineAnnealingLR(o, steps)
    for _ in range(steps):
        t = torch.randint(0, ntask, (16,)); n = int(torch.randint(5, 21, (1,))); i = torch.randperm(NP); a, b = Ta[t][:, i], Tb[t][:, i]
        alt = Zp[torch.randint(0, len(Zp), (16, 1, 400))].expand(-1, NP-n, -1, -1); c = torch.cat([b[:, n:, None], alt], 2)
        l = -.5*p.cost(a[:, :n], b[:, :n], a[:, n:], c); loss = torch.nn.functional.cross_entropy(l.flatten(0, 1), torch.zeros(16*(NP-n), dtype=torch.long))
        o.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(p.parameters(), 1.); o.step(); sch.step()
    return p, loss.item()
print(f"{'':30s}"+"".join(f"{t:>18s}" for t in TASKS)+"   mean of last 5")
for k, ntask in ((8, 150), (12, 150), (8, 50), (8, 20)):
    p, l = train(k, ntask)
    for n in (5, 10, 20, 40):
        row, av = [], []
        for t in TASKS:
            q, qe, zq, zc, ex = bank[t]; er = []; zq_, zc_ = to(zq), to(zc)
            for zs, ze in ex:
                with torch.no_grad():
                    c = torch.cat([Zpool[None].expand(NT, -1, -1), zc_], 1); i = p.cost(to(zs[:n])[None], to(ze[:n])[None], zq_[None], c[None])[0].argmin(1).numpy()
                er += [TASKS[t][1](q[j:j+1], np.r_[pool, qe[j]][i[j]][None])[0] for j in range(NT)]
            er = np.array(er); av.append(100*(er < 1).mean()); row.append(f"{av[-1]:12.0f} /{100*(er<2).mean():4.0f}")
        print(f"k {k}, {ntask} old tasks, {n:2d} pairs  "+"".join(row)+f"{np.mean(av[1:]):12.1f}", flush=True)
