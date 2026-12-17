"""POST HOC diagnostic (written and run AFTER the v5 verdict; not a gate): fold-0 training environments only.
usage: python3 -I g2f_v5_posthoc_cert.py -> out_v5_gonogo/posthoc_certificate_diagnostic.json"""
# post hoc diagnostic (training environments of fold 0 only): can any worst-case certificate under unknown noise certify transport?
import sys, os
os.environ["OMP_NUM_THREADS"]="1"
sys.path.insert(0, "/home/user/world_models/strengthen/scripts")
import numpy as np, json, g2f_core as C, g2f_core_v5 as C5, genkd as GK
df = C.load(1); envs = C.all_envs(); test0 = C.cf_test_envs(envs, 0)
tr = df[~df.Env.isin(test0)].reset_index(drop=True)
Z = C5.hybrid_pcs()
FV = C5.FoldV5(tr, set(), Z, seed=0, with_oracle=False, with_kn=False)
F = FV.F; d = 2
out = {}
rng = np.random.default_rng(5900)
hy = list(FV.hy.index)
pairs = [tuple(rng.choice(hy, 2, replace=False)) for _ in range(200)]
for name, M, fe in (("(1,m)", F.models["un1"], lambda h: FV.feat[h][:2]), ("B5", FV.models["un5"], lambda h: FV.feat[h])):
    q = M.q
    # min and max of tr Gamma_00 over S_eta, and of the total shared variance at the mean features
    lo = M.support(np.kron(np.diag([1.0] + [0.0] * (q - 1)), np.eye(d)), None, -1)[0]
    hi = M.support(np.kron(np.diag([1.0] + [0.0] * (q - 1)), np.eye(d)), None, +1)[0]
    trM = float(np.trace(M.t_hat[0]))
    # worst-case expected loss of PI-UN (aggregated over the pairs, target unshared variance included) vs blind's worst case
    Ls, UV = [], []
    for a, b in pairs:
        u, v = fe(a), fe(b)
        Ls.append(M.minimax(u, v)[0]); UV.append((u, v))
    Q = sum(GK.GenKD.Q_of(L, u, v, d) for L, (u, v) in zip(Ls, UV)) / len(UV)
    W = sum(L.T @ L for L in Ls) / len(UV)
    Qb = sum(GK.GenKD.Q_of(np.zeros((d, d)), u, v, d) for (u, v) in UV) / len(UV)
    b_un = M.support(Q, W + np.eye(d), +1)[0]
    b_bl_hi = M.support(Qb, np.eye(d), +1)[0]
    b_bl_lo = M.support(Qb, np.eye(d), -1)[0]
    b_un_lo = M.support(Q, W + np.eye(d), -1)[0]
    out[name] = dict(trGamma00_range=[lo, hi], tr_t0=trM, trNrep=float(np.trace(F.N_rep)),
                     worst_loss_pi_un=b_un, best_loss_pi_un=b_un_lo, blind_loss_range=[b_bl_lo, b_bl_hi],
                     certified_gain_over_blind_best_case_for_blind=b_bl_lo - b_un)
print(json.dumps(out, indent=1))
json.dump(out, open("/home/user/world_models/strengthen/out_v5_gonogo/posthoc_certificate_diagnostic.json", "w"), indent=1)
