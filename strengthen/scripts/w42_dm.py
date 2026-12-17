"""W2-b / W3 dm_control unit: one (cell, seed) (PREREG_v4_2.md sections 4.2 and 5). -> strengthen/out_v42/dm/<cell>_s<seed>.json
Prints status and timing only.

usage: python3 -I w42_dm.py CELL SEED [--smoke]      CELL in R-MD R-GO F-MD F-GO R-NL; SEED 0-4
--smoke: 200 episodes in every fold, 100 evaluation episodes, seed 99 (never a confirmatory seed), 2 HH restarts.

Episode: task seed = episode seed; physics parameters xi drawn per episode (MD: link mass and inertia x exp(U[-.5,.5]), damping
of the two actuated dofs x exp(U[-1,1]); GO: actuator gear x exp(U[-.4,.4]), bias U[-.2,.2] added before the clip to [-1, 1]).
Context H = (qpos, qvel) after the suite's reset. Constant command x in [-1, 1]^2 for k control steps (k = 10; R-NL: 50).
Outcome: reacher = world (x, y) of body `finger`; finger = world (x, z) of geom `fingertip`. Every outcome, factual or
counterfactual, is computed by the same replay from the saved post-reset state (deterministic).
Residual rho = (y - mu(H, x)) / R_ws with mu an MLP (2 x 128, early stopping) fitted on fold A and clipped to the workspace disc
(centre: first link anchor; radius R_ws from the model geometry), so ||rho|| <= B = 2 deterministically.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import genkd as GK  # noqa: E402
import w42_cert as CE  # noqa: E402

CELL, SEED = sys.argv[1], int(sys.argv[2])
SMOKE = "--smoke" in sys.argv
TIMING = "--timing" in sys.argv          # S-11: full fold sizes, 300 evaluation episodes, seed 98 (never a confirmatory seed)
if SMOKE:
    SEED = 99
if TIMING:
    SEED = 98
TASK = {"R": ("reacher", "hard"), "F": ("finger", "turn_hard")}[CELL[0]]
DIST = "MD" if CELL.endswith("MD") or CELL == "R-NL" else "GO"
KSTEPS = 50 if CELL == "R-NL" else 10
NA, NB, NC, NEV, NOR = (200, 200, 200, 100, 200) if SMOKE else (8000, 8000, 4000, int(os.environ.get("DM_NEV", "10000")), 4000)  # cost rule: 4000
if TIMING:
    NEV = 300
NQ = 3
NC_SUB = [50, 100, 200] if SMOKE else [500, 1000, 2000, 4000]
HH_RESTARTS = 2 if SMOKE else 20
PI_UN_SUB = 10                         # unknown-noise sensitivity rules on every 10th evaluation pair
d = 2
OUT = "/home/user/world_models/strengthen/out_v42" + ("_smoke" if SMOKE else "_timing" if TIMING else "") + "/dm"
os.makedirs(OUT, exist_ok=True)
path = f"{OUT}/{CELL}_s{SEED}.json"
if os.path.exists(path):
    if SMOKE or TIMING:
        os.remove(path)
    else:
        print("REFUSED: output exists (v4.4: confirmatory outputs are never reused or skipped):", path, flush=True); sys.exit(2)
T = {}
t_start = time.time()

# ---------------------------------------------------------------------------------------------------------------- simulator
os.environ.setdefault("MUJOCO_GL", "egl")
from dm_control import suite  # noqa: E402

env = suite.load(*TASK, task_kwargs={"random": 0})
phys = env.physics
NSUB = env._n_sub_steps
mdl = phys.model
if TASK[0] == "reacher":
    LINKS = [["arm"], ["hand", "finger"]]
    DOFS = ["shoulder", "wrist"]
    anchor = np.array(phys.named.model.body_pos["arm"][:2])
    R_WS = float(np.linalg.norm(phys.named.model.body_pos["hand"][:2]) + np.linalg.norm(phys.named.model.body_pos["finger"][:2]))
    PLANE = [0, 1]
else:
    LINKS = [["proximal"], ["distal"]]
    DOFS = ["proximal", "distal"]
    anchor = np.array(phys.named.model.body_pos["proximal"])[[0, 2]]
    R_WS = float(np.linalg.norm(phys.named.model.body_pos["distal"][[0, 2]])
                 + np.linalg.norm(phys.named.model.geom_pos["fingertip"][[0, 2]]))
    PLANE = [0, 2]
NOM = dict(mass=mdl.body_mass.copy(), inertia=mdl.body_inertia.copy(), damping=mdl.dof_damping.copy(),
           gear=mdl.actuator_gear.copy())
B_RHO = 2.0
CELL_ID = ["R-MD", "R-GO", "F-MD", "F-GO", "R-NL"].index(CELL)


def outcome():
    if TASK[0] == "reacher":
        return np.array(phys.named.data.xpos["finger"][PLANE])
    return np.array(phys.named.data.geom_xpos["fingertip"][PLANE])


def episode(fold, i):
    """reset with the episode seed, draw xi, return (state, H, xi)."""
    ss = np.random.SeedSequence([CELL_ID, SEED, fold, i])
    s_task, s_par = ss.spawn(2)
    env.task._random = np.random.RandomState(int(s_task.generate_state(1)[0]))
    r = np.random.default_rng(s_par)
    mdl.body_mass[:] = NOM["mass"]; mdl.body_inertia[:] = NOM["inertia"]
    mdl.dof_damping[:] = NOM["damping"]; mdl.actuator_gear[:] = NOM["gear"]
    bias = np.zeros(2)
    if DIST == "MD":
        f = np.exp(r.uniform(-0.5, 0.5, 2))
        for li, bodies in enumerate(LINKS):
            for b in bodies:
                bid = mdl.name2id(b, "body")
                mdl.body_mass[bid] *= f[li]; mdl.body_inertia[bid] *= f[li]
        g = np.exp(r.uniform(-1, 1, 2))
        for k, dn in enumerate(DOFS):
            mdl.dof_damping[mdl.name2id(dn, "joint")] *= g[k]
        xi = np.r_[f, g]
    else:
        gg = np.exp(r.uniform(-0.4, 0.4, 2))
        mdl.actuator_gear[:, 0] *= gg
        bias = r.uniform(-0.2, 0.2, 2)
        xi = np.r_[gg, bias]
    env.reset()
    st = phys.get_state().copy()
    H = np.r_[phys.data.qpos.copy(), phys.data.qvel.copy()]
    return st, H, xi, bias


def rollout(st, x, bias):
    phys.set_state(st)
    phys.forward()
    phys.set_control(np.clip(np.asarray(x) + bias, -1, 1))
    phys.step(KSTEPS * NSUB)
    return outcome()


def collect(fold, n, nact):
    """n episodes, nact uniform commands each (replays from one state). Returns H (n, h), X (n, nact, 2), Y (n, nact, 2), xi."""
    Hs, Xs, Ys, XIs = [], [], [], []
    r = np.random.default_rng([CELL_ID, SEED, fold, 10 ** 6])
    for i in range(n):
        st, H, xi, bias = episode(fold, i)
        X = r.uniform(-1, 1, (nact, 2))
        Y = np.stack([rollout(st, x, bias) for x in X])
        Hs.append(H); Xs.append(X); Ys.append(Y); XIs.append(xi)
    return np.array(Hs), np.array(Xs), np.array(Ys), np.array(XIs)


t0 = time.time()
DA = collect(0, NA, 1)
DB = collect(1, NB, 1)
DC = collect(2, NC, 1)
DE = collect(3, NEV, 1 + NQ)
DO = collect(4, NOR, 2)
T["simulate"] = time.time() - t0
T["per_episode_ms"] = 1e3 * T["simulate"] / (NA + NB + NC + NEV + NOR)

# ---------------------------------------------------------------------------------------------------------------- mean model
t0 = time.time()
from sklearn.neural_network import MLPRegressor  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
XA = np.c_[DA[0], DA[1][:, 0]]
sc = StandardScaler().fit(XA)
mlp = MLPRegressor(hidden_layer_sizes=(128, 128), early_stopping=True, random_state=SEED, max_iter=500).fit(sc.transform(XA), DA[2][:, 0])


def mu(H, X):
    m = mlp.predict(sc.transform(np.c_[H, X]))
    v = m - anchor
    nv = np.linalg.norm(v, axis=1, keepdims=True)
    return anchor + v * np.minimum(1.0, R_WS / np.maximum(nv, 1e-12))     # clip to the workspace disc


def rho_of(D, k):
    return (D[2][:, k] - mu(D[0], D[1][:, k])) / R_WS


rhoB, rhoC = rho_of(DB, 0), rho_of(DC, 0)
mlp_resid_B = float(np.mean(np.sum(rhoB ** 2, 1)))
T["mlp"] = time.time() - t0

# ---------------------------------------------------------------------------------------------------------------- bases, CV, models
BASES = {"lin": lambda x: np.c_[np.ones(len(x)), x],
         "linx": lambda x: np.c_[np.ones(len(x)), x, x[:, 0] * x[:, 1]],
         "quad": lambda x: np.c_[np.ones(len(x)), x, x ** 2]}
sup = np.random.default_rng(55).uniform(-1, 1, (2000, 2))
iu = np.triu_indices(d)
xB = DB[1][:, 0]
half = np.random.default_rng([CELL_ID, SEED, 77]).permutation(NB) < NB // 2
cv = {}
for bn, bf in BASES.items():
    m = GK.GenKD(bf(sup), d, "known", N0=np.zeros((d, d)))
    err = 0.0
    for tr in (half, ~half):
        t, _, _ = m.fit_moments(bf(xB[tr]), rhoB[tr])
        pred = np.einsum("nl,lij->nij", m.h_of(bf(xB[~tr])), t)[:, iu[0], iu[1]]
        y = (rhoB[~tr][:, :, None] * rhoB[~tr][:, None, :])[:, iu[0], iu[1]]
        err += np.mean((y - pred) ** 2)
    cv[bn] = float(err / 2)
best = sorted(BASES, key=lambda b: (cv[b], BASES[b](sup[:1]).shape[1]))[0]
bf = BASES[best]
q = bf(sup[:1]).shape[1]
t0 = time.time()
MK = GK.GenKD(bf(sup), d, "known", N0=np.zeros((d, d)))
tB, etaB, _ = MK.fit_moments(bf(xB), rhoB)
MK.set(tB, etaB)
kerK = MK.kerD_basis()
Gc, Nc = MK.centre()
MU = GK.GenKD(bf(sup), d, "unknown", N_lb=np.zeros((d, d)))
MU.set(*MU.fit_moments(bf(xB), rhoB)[:2])
kerU = MU.kerD_basis()
G00 = np.atleast_2d(Gc[:d, :d])
w_, V_ = np.linalg.eigh(rhoB.T @ rhoB / NB)                 # shrunk reuse: N = 0 known, so L_sr = I whenever m0 > 0
G00 = (V_ * np.maximum(w_, 0)) @ V_.T
L_sr = G00 @ np.linalg.pinv(G00)
T["models"] = time.time() - t0
# HH lifts (rank 4, single restarts) on the chosen basis
t0 = time.time()
import torch  # noqa: E402
sys.path.insert(0, "/home/user/world_models")
from cwk import kernels as KR  # noqa: E402
torch.set_num_threads(1)
S_ = KR.hh_moments(bf(xB), rhoB)
lifts = [KR.bm_lift(S_, q, d, 4, restarts=1, seed=1000 * SEED + k) for k in range(HH_RESTARTS)]
best4 = int(np.argmin([l_[1] for l_ in lifts[:4]]))
T["hh"] = time.time() - t0
# privileged oracle: free-Gamma LS on two-action replays (E[rho(a') rho(a)^T] = V Gamma U^T), PSD-clipped
r0, r1 = rho_of(DO, 0), rho_of(DO, 1)
U0, U1 = bf(DO[1][:, 0]), bf(DO[1][:, 1])
X = np.einsum("np,nq->npq", U1, U0).reshape(NOR, -1)
Bc = np.linalg.lstsq(X, (r1[:, :, None] * r0[:, None, :]).reshape(NOR, -1), rcond=None)[0]
Gor = np.zeros((q * d, q * d))
for c in range(q * q):
    pq_, qq_ = divmod(c, q)
    Gor[pq_ * d:(pq_ + 1) * d, qq_ * d:(qq_ + 1) * d] = Bc[c].reshape(d, d)
Gor = (Gor + Gor.T) / 2
w_, V_ = np.linalg.eigh(Gor)
Gor = (V_ * np.maximum(w_, 0)) @ V_.T

# ---------------------------------------------------------------------------------------------------------------- evaluation
t0 = time.time()
RULES = ["L_id", "centre", "minimax", "reuse", "shrunk_reuse", "blind", "hh_lift", "zc"]
rho_e = rho_of(DE, 0)
loss = {k: [] for k in RULES + ["hh_single", "hh_best4", "oracle", "pi_un_sub", "lid_un_sub", "minimax_sub"]}
Qacc = {k: 0 for k in RULES}
Wacc = {k: 0 for k in RULES}
npair, fails = 0, 0
for i in range(NEV):
    u = bf(DE[1][i:i + 1, 0])[0]
    Uu = GK.UV(u, d)
    for kq in range(1, 1 + NQ):
        v = bf(DE[1][i:i + 1, kq])[0]
        Vv = GK.UV(v, d)
        tgt = (DE[2][i, kq] - mu(DE[0][i:i + 1], DE[1][i:i + 1, kq])[0]) / R_WS
        L = {}
        L["L_id"], _ = MK.L_id(u, v, ker=kerK)
        Mc = Uu @ Gc @ Uu.T + Nc
        L["centre"] = Vv @ Gc @ Uu.T @ np.linalg.pinv(Mc)
        try:
            L["minimax"], _ = MK.minimax(u, v)
        except RuntimeError:
            L["minimax"] = np.zeros((d, d)); fails += 1
        L["reuse"], L["shrunk_reuse"], L["blind"] = np.eye(d), L_sr, np.zeros((d, d))
        Gl = lifts[best4][0]
        Ga, Gb = np.einsum("q,qdr->dr", u, Gl), np.einsum("q,qdr->dr", v, Gl)
        L["hh_lift"] = Gb @ Ga.T @ np.linalg.inv(Ga @ Ga.T + 1e-6 * np.eye(d))
        L["zc"] = MK.zc(u, v, ker=kerK)
        for k in RULES:
            loss[k].append(float(np.sum((tgt - L[k] @ rho_e[i]) ** 2)))
            Qacc[k] = Qacc[k] + GK.GenKD.Q_of(L[k], u, v, d)
            Wacc[k] = Wacc[k] + L[k].T @ L[k]
        hh = []
        for G_, _ in lifts:
            Ga, Gb = np.einsum("q,qdr->dr", u, G_), np.einsum("q,qdr->dr", v, G_)
            hh.append(float(np.sum((tgt - Gb @ Ga.T @ np.linalg.inv(Ga @ Ga.T + 1e-6 * np.eye(d)) @ rho_e[i]) ** 2)))
        loss["hh_single"].append(float(np.mean(hh)))
        loss["hh_best4"].append(hh[best4])
        Lo = Vv @ Gor @ Uu.T @ np.linalg.pinv(Uu @ Gor @ Uu.T + 1e-9 * np.eye(d))
        loss["oracle"].append(float(np.sum((tgt - Lo @ rho_e[i]) ** 2)))
        if npair % PI_UN_SUB == 0:                    # unknown-noise sensitivity (mu error violates E[b | H] = 0)
            try:
                Lu, _ = MU.minimax(u, v)
            except RuntimeError:
                Lu = np.zeros((d, d))
            Lid, ok = MU.L_id(u, v, ker=kerU)
            loss["pi_un_sub"].append(float(np.sum((tgt - Lu @ rho_e[i]) ** 2)))
            loss["lid_un_sub"].append(float(np.sum((tgt - (Lid if ok else Lu) @ rho_e[i]) ** 2)))
            loss["minimax_sub"].append(loss["minimax"][-1])
        npair += 1
T["evaluate"] = time.time() - t0
risk = {k: float(np.mean(v)) for k, v in loss.items()}
se = {k: float(np.std(v, ddof=1) / np.sqrt(len(v))) for k, v in loss.items()}
# share: 100 (R_blind - R) / (R_blind - R_floor) with R_floor = 0 (deterministic simulator; D1 needs a non-oracle denominator)
share = {k: 100 * (risk["blind"] - v) / risk["blind"] for k, v in risk.items() if not k.endswith("_sub")}

# ---------------------------------------------------------------------------------------------------------------- certificates
t0 = time.time()
Ah = CE.design_h(MK, bf, 2)
Ainv = np.linalg.inv(Ah)
xs = np.linspace(-1, 1, 41)
grid = np.stack(np.meshgrid(xs, xs, indexing="ij"), -1).reshape(-1, 2)
Hgrid = MK.h_of(bf(grid))
xs21 = np.linspace(-1, 1, 21)
Hgrid21 = MK.h_of(bf(np.stack(np.meshgrid(xs21, xs21, indexing="ij"), -1).reshape(-1, 2)))
order = np.random.default_rng([CELL_ID, SEED, 88]).permutation(NC)
xC, HC = DC[1][order, 0], None
HC = MK.h_of(bf(xC))
rC = rhoC[order]
exceed = float(np.mean(np.linalg.norm(rhoC, axis=1) > B_RHO + 1e-9))
cert = {}
for k in RULES:
    Q, W = Qacc[k] / npair, Wacc[k] / npair
    ent = dict(measured=risk[k], se_meas=se[k])
    try:
        _, lam = CE.dual_at(MK, Q, W, Eh=Ah[:, 0])            # v4.4: exact dual feasibility (PROOF_REVIEW 3.8)
    except RuntimeError:
        cert[k] = dict(ent, failed=True); continue
    sh = CE.shift(MK, lam, W)
    lo, hi = CE.g_range(lam, Ainv, Hgrid, B_RHO)
    g = CE.g_terms(lam, Ainv, HC, rC)
    ent["by_n"] = {}
    for n in NC_SUB:
        u_ = CE.ucbs(g[:n], lo, hi)
        ent["by_n"][str(n)] = {kk: vv + sh for kk, vv in u_.items()}
    ent["lo"], ent["hi"] = lo, hi
    ent["g_exceed"] = CE.g_exceed(g, hi)                       # v4.4: g_i > grid hi counted (PROOF_REVIEW 3.12)
    ent["theta"] = float(g.mean() + sh)
    ent["slack_var_range"] = dict(var=float(np.sqrt(np.var(g) * np.log(20) / len(g))), range=float((hi - lo) * np.log(20) / len(g)))
    try:                                               # I3 (21 x 21 grid constraints, 41 x 41 range check)
        t1 = time.time()
        lam3 = CE.dual_i3(MK, Q, W, Ainv, Hgrid21, B_RHO, NC)
        lam3, _ = CE.repair_dual(MK, lam3, Q, W, Ah[:, 0])     # v4.4: exact dual feasibility
        lo3, hi3 = CE.g_range(lam3, Ainv, Hgrid, B_RHO)
        g3 = CE.g_terms(lam3, Ainv, HC, rC)
        ent["i3"] = dict(bet=CE.BD.ucb_bet(g3, lo3, hi3, 0.05) + CE.shift(MK, lam3, W), seconds=time.time() - t1,
                         g_exceed=CE.g_exceed(g3, hi3))
    except RuntimeError:
        ent["i3"] = dict(failed=True)
    cert[k] = ent
T["certificates"] = time.time() - t0
res = dict(cell=CELL, seed=SEED, smoke=SMOKE, k_steps=KSTEPS, R_ws=R_WS, best=best, cv=cv, eta_n=float(etaB), tau=float(MK.tau),
           mlp_resid_B=mlp_resid_B, mlp_val_score=float(mlp.best_validation_score_), exceed=exceed,
           risk=risk, se=se, share=share, cert=cert, minimax_failures=fails, n_pairs=npair,
           solver=dict(GK.STATS), dual_repair=dict(CE.STATS_REPAIR), timing=dict(T, total=time.time() - t_start))
json.dump(res, open(path + ".tmp", "w"), default=float)
os.replace(path + ".tmp", path)
print(CELL, SEED, "done", f"{res['timing']['total']:.0f}s", {k: round(v, 2) if isinstance(v, float) else v for k, v in T.items()}, flush=True)
