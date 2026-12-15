"""ISR inference and calibration (DESIGN.md 3.3): library, frozen keypoint replay score, strata, cells, anchored Mondrian
calibration, identified sets and prediction sets. Pure numpy after the (torch) replay step."""
import os
import numpy as np
import torch
from sklearn.cluster import KMeans
from . import config as C, models as Mo, training as Tr
from .conformal import conformal_quantile

NSTEP_CTX = C.T - 2           # score frames t = 2..T-1
NSTEP_Q = C.READOUT_FRAME - 1  # query rollout predicts t = 2..8


def load_isr(seed, cfg_idx):
    ck = torch.load(os.path.join(Tr.CK, f"isr_seed{seed}_cfg{cfg_idx}.pt"))
    m = Tr.ISRModel(ck["hidden"])
    m.load_state_dict(ck["state"])
    return m.eval(), ck


@torch.no_grad()
def descriptors(model, id_traj, bs=500):
    """id_traj (N,6,T-1,9) -> phi (N,dphi) from all six ID trials."""
    return torch.cat([model.q(id_traj[i:i + bs]) for i in range(0, len(id_traj), bs)]).numpy()


def build_library(phi_tr, theta_tr, S=C.S_LIB, K_b=C.K_B):
    """Standardise by D_tr mean/sd (13.5), trim 10-NN outliers (S-21), farthest-point sampling from the point nearest the
    mean (13.6), k-means (k-means++, 10 restarts, seed 0) of the library."""
    mu, sd = phi_tr.mean(0), phi_tr.std(0) + 1e-8
    z = (phi_tr - mu) / sd
    from sklearn.neighbors import NearestNeighbors
    d10 = NearestNeighbors(n_neighbors=11).fit(z).kneighbors(z)[0][:, -1]
    keep = np.nonzero(d10 <= np.percentile(d10, 99))[0]
    zk = z[keep]
    start = int(np.argmin(((zk - zk.mean(0)) ** 2).sum(1)))
    sel = [start]
    dmin = ((zk - zk[start]) ** 2).sum(1)
    for _ in range(S - 1):
        j = int(np.argmax(dmin))
        sel.append(j)
        dmin = np.minimum(dmin, ((zk - zk[j]) ** 2).sum(1))
    idx = keep[np.array(sel)]
    zl = z[idx]
    km = KMeans(n_clusters=K_b, init="k-means++", n_init=10, random_state=0).fit(zl)
    return dict(idx=idx, phi=phi_tr[idx], z=zl, b=km.labels_.astype(int), mu=mu, sd=sd, theta=theta_tr[idx],
                centroids=km.cluster_centers_)


@torch.no_grad()
def replay(model, lib_phi, ctx_z, qry_z, n_ctx=8):
    """Batched keypoint replay of all library members. ctx_z (N,T,K,4) observed context states; qry_z (N,Tq,K,4).
    Returns L_raw (N,S) = sum_{t=2}^{T-1} ||khat_t - kobs_t||^2 (px^2) and Yhat (N,S) = x of the right keypoint at query frame 8."""
    N, S = ctx_z.shape[0], lib_phi.shape[0]
    phi = torch.as_tensor(lib_phi, dtype=torch.float32)
    L = np.zeros((N, S), np.float32)
    Y = np.zeros((N, S), np.float32)
    for i in range(0, N, n_ctx):
        zc, zq = ctx_z[i:i + n_ctx], qry_z[i:i + n_ctx]
        n = zc.shape[0]
        ph = phi.unsqueeze(0).expand(n, S, -1).reshape(n * S, -1)
        z1 = zc[:, 1].unsqueeze(1).expand(n, S, C.K_OBJ, 4).reshape(n * S, C.K_OBJ, 4)
        pred = Mo.rollout(model.f, z1, Tr.zeros_a(n * S), ph, NSTEP_CTX).reshape(n, S, NSTEP_CTX, C.K_OBJ, 2)
        tgt = zc[:, 2:2 + NSTEP_CTX, :, :2].unsqueeze(1)
        L[i:i + n] = ((pred - tgt) ** 2).sum((-1, -2, -3)).numpy()
        q1 = zq[:, 1].unsqueeze(1).expand(n, S, C.K_OBJ, 4).reshape(n * S, C.K_OBJ, 4)
        pq = Mo.rollout(model.f, q1, Tr.zeros_a(n * S), ph, NSTEP_Q).reshape(n, S, NSTEP_Q, C.K_OBJ, 2)
        Y[i:i + n] = pq[:, :, -1, 1, 0].numpy()
    return L, Y


def anchors(phi_eps, lib):
    z = (phi_eps - lib["mu"]) / lib["sd"]
    d = ((z[:, None, :] - lib["z"][None]) ** 2).sum(-1)
    return d.argmin(1)


class Design:
    """Frozen design quantities from D_des (sigma_k^2, c_0, m cut-points) and the cell structure with merges (13.8)."""

    def __init__(self, lib, L_des, anchor_des, flag_des, n_cal, n_min=C.N_MIN):
        self.lib, self.n_min = lib, n_min
        nco = NSTEP_CTX * C.K_OBJ * 2
        a = L_des[np.arange(len(L_des)), anchor_des]
        self.sigma2 = float(np.mean(a / nco))
        s = self._rel(L_des)
        self.c0 = float(np.median(s[np.arange(len(s)), anchor_des]))
        cnt = np.log((s <= self.c0).sum(1))
        self.med = {f: float(np.median(cnt[flag_des == f])) for f in (0, 1)}
        m = self.m_of(s, flag_des)
        b = lib["b"][anchor_des]
        scale = n_cal / len(L_des)
        self._merge(b, flag_des, m, scale)

    def _rel(self, L):
        s = L / self.sigma2
        return s - s.min(1, keepdims=True)

    def m_of(self, s, flag):
        cnt = np.log((s <= self.c0).sum(1))
        med = np.where(flag == 1, self.med[1], self.med[0])
        return np.where(cnt > med, 2, 1)

    def _merge(self, b, flag, m, scale):
        K = C.K_B
        cen = {j: self.lib["z"][self.lib["b"] == j].mean(0) for j in range(K)}
        w = {j: int((self.lib["b"] == j).sum()) for j in range(K)}
        # cells[f][rep] = {1: count, 2: count} or {0: count}
        cells = {f: {j: {1: scale * np.sum((b == j) & (flag == f) & (m == 1)), 2: scale * np.sum((b == j) & (flag == f) & (m == 2))} for j in range(K)} for f in (0, 1)}
        members = {f: {j: [j] for j in range(K)} for f in (0, 1)}
        self.merge_log = []
        while True:
            cand = [(cnt, rep, f, mm) for f in (0, 1) for rep, d in cells[f].items() for mm, cnt in d.items() if cnt < self.n_min]
            if not cand:
                break
            cnt, rep, f, mm = min(cand, key=lambda x: (x[0], x[1], x[2], x[3]))
            d = cells[f][rep]
            if mm != 0 and len(d) == 2:      # m-sibling exists: merge m-levels
                cells[f][rep] = {0: d[1] + d[2]}
                self.merge_log.append(("m", f, rep))
                continue
            reps = [r for r in cells[f] if r != rep]
            if not reps:
                break
            c = np.average([cen[j] for j in members[f][rep]], axis=0, weights=[w[j] for j in members[f][rep]])
            near = min(reps, key=lambda r: ((np.average([cen[j] for j in members[f][r]], axis=0, weights=[w[j] for j in members[f][r]]) - c) ** 2).sum())
            d2 = cells[f][near]
            if 0 in d or 0 in d2:
                tot = sum(d.values()) + sum(d2.values())
                cells[f][near] = {0: tot}
            else:
                cells[f][near] = {1: d[1] + d2[1], 2: d[2] + d2[2]}
            del cells[f][rep]
            members[f][near] += members[f][rep]
            del members[f][rep]
            self.merge_log.append(("b", f, rep, near))
        self.cells, self.members = cells, members
        self.rep = {f: np.zeros(K, int) for f in (0, 1)}
        for f in (0, 1):
            for r, ms in members[f].items():
                for j in ms:
                    self.rep[f][j] = r
        # delta groups: union of cluster merges made for either flag
        parent = list(range(K))
        def find(x):
            while parent[x] != x:
                x = parent[x]
            return x
        for f in (0, 1):
            for r, ms in members[f].items():
                for j in ms:
                    parent[find(j)] = find(ms[0])
        self.dgroup = np.array([find(j) for j in range(K)])

    def cell_id(self, b, flag, m):
        """Cell label array: (rep cluster, flag, m or 0 if m-merged). b, flag, m are arrays of the same shape."""
        b, flag, m = np.broadcast_arrays(np.asarray(b), np.asarray(flag), np.asarray(m))
        out = np.zeros(b.shape, dtype=np.int64)
        for f in (0, 1):
            rep = self.rep[f][b]
            merged = np.array([(0 in self.cells[f][r]) if r in self.cells[f] else False for r in range(C.K_B)])
            mm = np.where(merged[rep], 0, m)
            out = np.where(flag == f, rep * 10 + f * 3 + mm, out)
        return out


class Calibrator:
    """Anchored Mondrian calibration (3.3). Fit on D_cal arrays; predict sets for any split."""

    def __init__(self, design, L_cal, Y_cal, anchor_cal, flag_cal, y_cal, anchor_override=None):
        d = self.d = design
        lib = d.lib
        a = anchor_cal if anchor_override is None else anchor_override
        s_all = d._rel(L_cal)
        n = len(L_cal)
        s_i = s_all[np.arange(n), a]
        m_i = d.m_of(s_all, flag_cal)           # t(C_i) is a function of the (true) context only
        b_i = lib["b"][a]
        kappa = d.cell_id(b_i, flag_cal, m_i)
        e_i = np.abs(y_cal - Y_cal[np.arange(n), a])
        self.tau = {int(k): conformal_quantile(s_i[kappa == k], C.ALPHA1) for k in np.unique(kappa)}
        self.counts = {int(k): int((kappa == k).sum()) for k in np.unique(kappa)}
        dg = d.dgroup[b_i]
        self.delta = {int(g): conformal_quantile(e_i[dg == g], C.ALPHA2) for g in np.unique(dg)}
        self.delta_bar = float(np.median([self.delta[int(g)] for g in np.unique(d.dgroup)]))
        self.s_cal_anchor = s_i

    def predict(self, L, Y, flag, return_mask=False, argmin_only=False):
        d = self.d
        s = d._rel(L)
        N, S = L.shape
        m = d.m_of(s, flag)
        bj = d.lib["b"]
        lo = np.zeros(N); hi = np.zeros(N); nI = np.zeros(N, int)
        dl = np.array([self.delta[int(g)] for g in d.dgroup[bj]])         # per-member delta
        masks = np.zeros((N, S), bool) if return_mask else None
        for i in range(N):
            if argmin_only:
                I = np.zeros(S, bool); I[int(np.argmin(L[i]))] = True
            else:
                cid = d.cell_id(bj, np.full(S, flag[i]), np.full(S, m[i]))
                thr = np.array([self.tau.get(int(c), np.inf) for c in cid]) if False else self._thr(cid)
                I = s[i] <= thr
            nI[i] = I.sum()
            lo[i] = (Y[i][I] - dl[I]).min(); hi[i] = (Y[i][I] + dl[I]).max()
            if return_mask:
                masks[i] = I
        out = dict(lo=lo, hi=hi, nI=nI)
        if return_mask:
            out["mask"] = masks
        return out

    def _thr(self, cid):
        u, inv = np.unique(cid, return_inverse=True)
        return np.array([self.tau.get(int(c), np.inf) for c in u])[inv]

    def anchor_in_set(self, L, anchor, flag):
        d = self.d
        s = d._rel(L)
        N = len(L)
        m = d.m_of(s, flag)
        cid = d.cell_id(d.lib["b"][anchor], flag, m)
        return s[np.arange(N), anchor] <= self._thr(cid)
