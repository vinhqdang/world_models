"""Pre-rule, genotype-only exploration for v5 (no yield or moisture value is read). Run from a scratch dir:
python3 -I g2f_v5_preflight_geno.py <geno_thin20.npz> <trait.csv> <pcs_out.npy>; then the A1 block below with the same files."""
# genotype-only exploration (no yield/moisture values read)
import sys, numpy as np, pandas as pd
z = np.load(sys.argv[1]); X = z["X"].astype(np.float32); S = z["samples"]
tr = pd.read_csv(sys.argv[2], usecols=["Env","Hybrid","Hybrid_Parent1","Hybrid_Parent2","Silk_DAP_days"], low_memory=False)
th = tr.Hybrid.unique()
inv = set(S)
print("trait hybrids", len(th), "genotyped", sum(h in inv for h in th))
plots = tr.Hybrid.isin(inv).mean(); print("plot fraction genotyped", plots)
keep = np.isin(S, th)
G = X[keep]; names = S[keep]
miss = (G < 0)
maf_p = np.where(miss, np.nan, G).astype(float)
p = np.nanmean(maf_p, 0) / 2
ok = (np.minimum(p, 1-p) >= 0.05) & (miss.mean(0) <= 0.2)
print("snps kept", ok.sum(), "of", G.shape[1])
Gm = np.where(miss[:, ok], (2*p[ok])[None,:], G[:, ok]) - 2*p[ok][None,:]
Gs = Gm / np.sqrt(2*p[ok]*(1-p[ok]))[None,:]
U, s, Vt = np.linalg.svd(Gs, full_matrices=False)
ev = s**2/np.sum(s**2); print("var expl top10", np.round(ev[:10],4), "cum", np.round(np.cumsum(ev[:10]),3))
pcs = pd.DataFrame(U[:, :10]*s[:10], index=names, columns=[f"z{i+1}" for i in range(10)])
hy = tr.groupby("Hybrid").agg(p2=("Hybrid_Parent2","first"), silk=("Silk_DAP_days","mean"), nenv=("Env","nunique"))
hy = hy.join(pcs, how="inner")
print("top testers", hy.p2.value_counts().head(8).to_dict())
for c in pcs.columns[:6]:
    v = hy[c]; 
    import scipy.stats as st
    print(c, "corr silk %.2f" % hy[[c,"silk"]].corr().iloc[0,1], "kurt %.2f" % st.kurtosis(v), "eta2 tester %.2f" % (hy.groupby("p2")[c].transform("mean").var()/v.var()))
np.save(sys.argv[3], dict(names=names, pcs=U[:, :10]*s[:10], ev=ev[:10]), allow_pickle=True)

# ---- A1 / ker D check (originally a separate script, run right after the block above)
if len(sys.argv) > 3:
    import sys, numpy as np, pandas as pd
    sys.path.insert(0, "/home/user/world_models/strengthen/scripts")
    import genkd as GK
    D = np.load(sys.argv[3], allow_pickle=True).item()
    tr = pd.read_csv(sys.argv[2], usecols=["Env","Hybrid","Silk_DAP_days"], low_memory=False)
    hy = tr.groupby("Hybrid").agg(silk=("Silk_DAP_days","mean"), nenv=("Env","nunique"))
    pcs = pd.DataFrame(D["pcs"], index=D["names"], columns=[f"z{i+1}" for i in range(10)])
    hy = hy[(hy.nenv>=3) & hy.silk.notna()].join(pcs, how="inner")
    hy["m"] = (hy.silk-hy.silk.mean())/hy.silk.std()
    for c in pcs.columns: hy[c] = (hy[c]-hy[c].mean())/hy[c].std()
    print("n hybrids", len(hy))
    for cols in (["m"], ["z1","z2"], ["m","z1"], ["m","z1","z2"], ["z1","z2","z3"], ["m","z1","z2","z3"]):
        P = np.c_[np.ones(len(hy)), hy[cols].values]
        pairs = [(j,k) for j in range(P.shape[1]) for k in range(j, P.shape[1])]
        M = np.stack([P[:,j]*P[:,k] for j,k in pairs],1); M = M/np.linalg.norm(M,axis=0)
        s = np.linalg.svd(M, compute_uv=False)
        mod = GK.GenKD(P, 2, "unknown", N_lb=np.eye(2)*0.1)
        ker = mod.kerD_basis()
        q = P.shape[1]
        print(cols, "r", mod.r, "of", len(pairs), "min sv %.3f cond %.1f" % (s.min(), s.max()/s.min()), "dim kerD", len(ker), "expected tau-odd+noise", q*(q-1)//2*1 + 3)
