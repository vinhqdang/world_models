"""The predictable subspace of 2610.26979 on the reacher, same fit as `../cube/lp2.py` (written from the paper's equations). usage: rival.py STEPS"""
from look import *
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
    Z, Q, A, E = data(); M, r = fit_normal(Z, E, 0, int(sys.argv[1])//max(1, len(Z)//1024)); np.save(OUT+"/rival.npy", M); print("r, first 12", r[:12].round(3)); Y = np.c_[np.cos(Q[:, 0]), np.sin(Q[:, 0]), np.cos(Q[:, 1]), np.sin(Q[:, 1])]; tr = E % 4 > 0
    for k in (2, 4, 8, 16, 32): X = np.c_[(Z-Z.mean(0))@M[:, :k], np.ones(len(Z))]; b = np.linalg.lstsq(X[tr], Y[tr], rcond=None)[0]; print("predictable", k, "R2 cos1 sin1 cos2 sin2", (1-((X[~tr]@b-Y[~tr])**2).mean(0)/Y[~tr].var(0)).round(2))
