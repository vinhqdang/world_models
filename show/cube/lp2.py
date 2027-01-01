"""The rival in full: "Latent Projection for Latent Planning" (arXiv 2610.26979), written from the paper's equations (8), (9), (12), not from its code.
A = Q B Q', Q = exp(skew), B = 96 planes r R(theta), r = |u| / sqrt(1 + u^2); fit sum over t = 1..4 of |A^t z - z_(t)|^2 with AdamW, rate 1e-3,
batch 1024, 50 epochs (more epochs here as the video is smaller); keep the k directions with largest r. Latents are used as they are, as in the paper.
Differences from the paper: our video (the frames used for all other coordinates here), not the 10,000 training episodes. usage: lp2.py SEED EPOCHS"""
from pred import *
def fit_normal(Z, EP, seed=0, epochs=50, H=4, P=96):
    torch.set_grad_enabled(True); torch.manual_seed(seed); n = Z.shape[1]; X = torch.tensor(Z, dtype=torch.float32); i = np.array([j for j in range(len(Z)-H) if EP[j] == EP[j+H]])
    K = torch.nn.Parameter(.01*torch.randn(n, n)); u = torch.nn.Parameter(torch.ones(P)*3); th = torch.nn.Parameter(.01*torch.randn(P)); opt = torch.optim.AdamW([K, u, th], 1e-3)
    def A():
        Q = torch.linalg.matrix_exp(K-K.T); r = u.abs()/torch.sqrt(1+u**2); c, s = r*torch.cos(th), r*torch.sin(th); B = torch.zeros(n, n); a = torch.arange(P)*2
        B = B.index_put((a, a), c).index_put((a+1, a+1), c).index_put((a, a+1), -s).index_put((a+1, a), s); return Q@B@Q.T, Q, r
    for ep in range(epochs):
        tot = 0
        for b in torch.randperm(len(i)).split(1024):
            j = i[b.numpy()]; M, _, _ = A(); y = X[j]; loss = 0
            for t in range(1, H+1): y = y@M.T; loss = loss+((y-X[j+t])**2).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()*len(j)
        if ep % 250 == 249 or ep == epochs-1: print("epoch", ep+1, "loss", round(tot/len(i), 3), flush=True)
    Q, r = (x.detach() for x in A()[1:]); torch.set_grad_enabled(False); o = torch.argsort(r, descending=True); return torch.stack([Q[:, 2*o], Q[:, 2*o+1]], 2).reshape(n, -1).double().numpy(), r[o].numpy()
if __name__ == "__main__":
    mu, F, _, c, load, Q, Z, EP_ = families(); a = G.M.joint("object_joint_0").qposadr[0]; cp = Q[:, a:a+3]; B = np.load(OUT+"/infer.npy", allow_pickle=True).item(); h = np.array([G.held(q) for q in Q]); print("frames", len(Z))
    M, r = fit_normal(Z, EP_, int(sys.argv[1]), int(sys.argv[2])); np.save(OUT+f"/lp2_{sys.argv[1]}.npy", M); print("r, first 12", r[:12].round(3)); F = {"commanded + 4 slow": F["commanded + 4 slow"]}
    for k in (2, 4, 8, 16, 32, 64): F[f"projection k {k}"] = finish(M[:, :k], Z, EP_)
    for nm, (W, v) in F.items(): X = np.c_[(Z[h]-mu)@W, np.ones(h.sum())]; print(nm, "place read, rms cm", (100*np.sqrt(((X@np.linalg.lstsq(X, cp[h], rcond=None)[0]-cp[h])**2).mean(0))).round(1))
    for nm, (W, v) in F.items():
        av = []; f = (Z-mu)@W
        for t, (z0, z1, c0, c1) in B.items():
            er = []; a0, a1 = (z0-mu)@W, (z1-mu)@W
            for rep in range(40):
                pm = np.random.default_rng(rep).permutation(80); tr = pm[:20]; T, w, C = density(a0[tr], a1[tr], v, v/v.min())
                for j in pm[40:44]: x = a0[j]; d = np.r_[f, a1[j:j+1]]-(T*x+np.r_[x, 1]@w); q = ((d@C)*d).sum(1).argmin(); er.append(np.linalg.norm((cp[q] if q < len(cp) else c1[j])-c1[j]))
            av.append(100*(np.array(er) < .04).mean())
        print(f"{nm:26s}pairs"+"".join(f"{x:6.0f}" for x in av)+f"  mean {np.mean(av):5.1f}", flush=True)
