"""PSO3 + PSO4 night-level heterogeneity analysis. Implements PSO_NIGHTS_PLAN.md.

  python pso_nights.py <PSO3 DataTables> <PSO4 DataTables>             main run, A shuffled within person
  python pso_nights.py <PSO3 DataTables> <PSO4 DataTables> --power     planted-effect sensitivity (shuffled A)
  python pso_nights.py <PSO3 DataTables> <PSO4 DataTables> --null 40   p-values over 40 shuffles (fast setting)
  ... --real                                                           true A (not for development)
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import SplineTransformer

MIN, HOUR, DAY = 60 * 10**9, 3600 * 10**9, 86400 * 10**9  # nanoseconds
K, REPS, SEED = 10, 20, 11  # folds by person, random fold assignments, shuffle seed
ALPHAS = np.logspace(0, 5, 6)  # ridge penalties, chosen by inner person-folds
CONT = ["bed", "last", "slope", "mean3", "sd3", "low24", "iob", "carb4", "basal", "hour", "ex", "pre_low", "pre_sd"]
BIN = ["snack", "basal_chg", "trial4"]
PRED, NC = CONT + BIN, len(CONT)
OUT = {"low": "% below 70 (percentage points)", "mean": "mean glucose (mg/dL)"}
FILES = {3: dict(sess="Session.txt", glu="SessionGlucose.txt", cgm="cgm.txt", pump="pump.txt"),
         4: dict(sess="PSO4Session.txt", glu="PSO4SessionGlucose.txt", cgm="PSO4CGM.txt", pump="PSO4Pump.txt")}
EMPTY = (np.array([], np.int64), np.array([], float))
EMPTY_PA = dict(bt=EMPTY[0], ba=EMPTY[1], kt=EMPTY[0], kc=EMPTY[1], rt=EMPTY[0], rr=EMPTY[1])
CHECKS = [0]  # number of "predictor record precedes SysStartDt" assertions executed
MAIN_SPECS = [("CONST", "const", None, 0), ("BED", "bed", None, 0), ("FULL", "full", None, 0), ("GB", "gbe", None, 0)]
FAST_SPECS = [("CONST", "const", None, 0), ("BED", "bed", None, 0), ("FULL", "full", None, 0)]
G = {}  # shared arrays for forked workers


# ---------- loading (selection as in pso_pooled.load; no bedtime adjustment, no log) ----------
def ns(x):
    return pd.to_datetime(x).to_numpy().astype("datetime64[ns]").astype(np.int64)


def hi_before(t, S):
    """One past the last record with time < S. Asserts the last record used precedes SysStartDt."""
    h = int(np.searchsorted(t, S, "left"))
    assert h == 0 or t[h - 1] < S, "predictor record at or after SysStartDt"
    CHECKS[0] += 1
    return h


def pump_arrays(g):
    def arr(mask, col):
        h = g[mask].sort_values("t", kind="stable")
        return h.t.to_numpy(), h[col].to_numpy(float)
    bt, ba = arr(g.bol.notna(), "bol")
    kt, kc = arr(g.carb.notna(), "carb")
    rt, rr = arr(g.bas.notna(), "bas")
    return dict(bt=bt, ba=ba, kt=kt, kc=kc, rt=rt, rr=rr)


def daily_insulin(pa, t0):
    """Mean over days with bolus records (days entirely before t0's day) of bolus sum + 24 x time-weighted basal rate."""
    days = np.unique(pa["bt"][pa["bt"] < t0] // DAY)
    days = days[days < t0 // DAY]
    tot = []
    for d in days:
        a, b = d * DAY, (d + 1) * DAY
        bol = pa["ba"][(pa["bt"] >= a) & (pa["bt"] < b)].sum()
        i0, i1 = np.searchsorted(pa["rt"], [a, b], "left")
        rs = np.r_[pa["rr"][i0 - 1] if i0 else np.nan, pa["rr"][i0:i1]]  # rate in effect at each step
        ts = np.r_[a, pa["rt"][i0:i1], b]
        dur, ok = np.diff(ts), ~np.isnan(rs)
        if ok.any() and dur[ok].sum() > 0:
            tot.append(bol + 24 * (rs[ok] * dur[ok]).sum() / dur[ok].sum())
    return np.mean(tot) if tot else np.nan


def features(s, cg, pu):
    names = ["last", "slope", "mean3", "sd3", "low24", "iob", "carb4", "basal", "pre_low", "pre_sd", "mdi"]
    out = {k: np.full(len(s), np.nan) for k in names}
    cgm = {i: (g.t.to_numpy(), g.v.to_numpy()) for i, g in cg.groupby("id")}
    pump = {i: pump_arrays(g) for i, g in pu.groupby("id")}
    rat = lambda x, m: x / m if (np.isfinite(m) and m > 0) else np.nan
    for i, g in s.groupby("id"):
        ct, cv = cgm.get(i, EMPTY)
        pa = pump.get(i, EMPTY_PA)
        t0 = int(g["first"].iloc[0])  # first randomised session of this person in this trial
        pre = cv[:hi_before(ct, t0)]
        mdi = daily_insulin(pa, t0)
        rows = g.index.to_numpy()
        out["mdi"][rows] = mdi
        if len(pre):
            out["pre_low"][rows] = 100 * np.mean(pre < 70)
        if len(pre) > 1:
            out["pre_sd"][rows] = pre.std(ddof=1)
        for pos, S in zip(rows, g.S.to_numpy()):
            h = hi_before(ct, S)
            if h:
                out["last"][pos] = cv[h - 1]
            lo = np.searchsorted(ct, S - 30 * MIN, "left")
            if h - lo >= 3:  # linear slope over the last 30 min, mg/dL per hour (needs 3+ readings)
                x = (ct[lo:h] - S) / HOUR - ((ct[lo:h] - S) / HOUR).mean()
                y = cv[lo:h]
                out["slope"][pos] = (x * (y - y.mean())).sum() / (x * x).sum() if (x * x).sum() > 0 else np.nan
            lo = np.searchsorted(ct, S - 3 * HOUR, "left")
            if h - lo >= 2:
                out["mean3"][pos], out["sd3"][pos] = cv[lo:h].mean(), cv[lo:h].std(ddof=1)
            lo = np.searchsorted(ct, S - 24 * HOUR, "left")
            if h - lo >= 1:
                out["low24"][pos] = 100 * np.mean(cv[lo:h] < 70)
            # pump: bolus insulin on board (linear decay over 4 h), carbohydrate in 4 h, current basal rate
            hb = hi_before(pa["bt"], S)
            lo = np.searchsorted(pa["bt"], S - 4 * HOUR, "left")
            iob = np.sum(pa["ba"][lo:hb] * (1 - (S - pa["bt"][lo:hb]) / (4 * HOUR)))
            out["iob"][pos] = rat(iob, mdi)
            hk = hi_before(pa["kt"], S)
            out["carb4"][pos] = np.sum(pa["kc"][np.searchsorted(pa["kt"], S - 4 * HOUR, "left"):hk])
            hr = hi_before(pa["rt"], S)
            out["basal"][pos] = rat(pa["rr"][hr - 1], mdi) if hr else np.nan
    for k, v in out.items():
        s[k] = v
    return s


def load_trial(D, k):
    f = FILES[k]
    R = lambda name, cols=None: pd.read_csv(f"{D}/{name}", sep="|", low_memory=False, encoding="latin1", usecols=cols)
    par, ph = f"ParentPSO{k}SessionID", f"PSO{k}PtPhase"
    sa = R(f["sess"]).dropna(subset=["SysStartDt"])
    sa["t"] = ns(sa.SysStartDt)
    rand = sa[ph] == "Home Use Clinical Trial Phase"
    first = sa[rand].groupby("DeidentID").t.min()
    s = sa[rand & (sa["StatsValidNight" if k == 3 else "ValidNight"].astype(str) == "True")]
    g = R(f["glu"])
    g = g[(g.CGMGlucose > 0) & g[par].isin(s.RecID)]
    x = g.CGMGlucose
    q = pd.DataFrame({"p": g[par], "low": 100 * (x < 70), "mean": x}).groupby("p").mean()
    s = s.merge(q, left_on="RecID", right_index=True)
    s = s.assign(on=(s.AlgoActive == "ON").astype(float))
    c = s.groupby("DeidentID").on.agg(["sum", "size"])
    ok = c.index[np.minimum(c["sum"], c["size"] - c["sum"]) >= 10]  # balance rule of pso_pooled.load
    s = s[s.DeidentID.isin(ok)].reset_index(drop=True)
    s = s.assign(id=f"{k}-" + s.DeidentID.astype(str), first=s.DeidentID.map(first).astype(np.int64), S=s.t,
                 trial4=float(k == 4), bed=s.BloodGlucBedTime.astype(float),
                 hour=(pd.to_datetime(s.SysStartDt).dt.hour.astype(float) + 12) % 24,  # nights span midnight
                 snack=s.Snack.map({"Yes": 1.0, "No": 0.0}),
                 basal_chg=s.BasalRateChanges.map({"Yes": 1.0, "No": 0.0}),
                 ex=np.where(s.ExerciseToday == "No", 0.0,
                             s.ExerciseIntensity.map({"Low": 1.0, "Medium": 2.0, "High": 3.0})))
    c = R(f["cgm"], ["DeidentID", "DataDtTm", "CGM", "Units"]).dropna(subset=["DataDtTm"])
    c = c[(c.CGM > 0) & c.DeidentID.isin(ok)]
    met = c.Units.astype(str) == "Metric"  # this file records mmol/L for some people; SessionGlucose is mg/dL throughout
    assert c.groupby("DeidentID").Units.nunique().max() <= 1
    c.loc[met, "CGM"] *= 18.018
    print(f"  PSO{k}: CGM rows in mmol/L converted {int(met.sum())} of {len(c)}, people {c[met].DeidentID.nunique()}")
    cg = pd.DataFrame({"id": f"{k}-" + c.DeidentID.astype(str), "t": ns(c.DataDtTm), "v": c.CGM.astype(float)})
    cols = ["DeidentID", "DataDtTm", "BasalRt", "BolusDeliv", "BWZCarbInput"]
    u = R(f["pump"], cols).dropna(subset=["DataDtTm"])
    u = u[u.DeidentID.isin(ok)]
    n0 = len(u)
    u = u.drop_duplicates(cols)
    pu = pd.DataFrame({"id": f"{k}-" + u.DeidentID.astype(str), "t": ns(u.DataDtTm), "bas": u.BasalRt.astype(float),
                       "bol": u.BolusDeliv.astype(float), "carb": u.BWZCarbInput.astype(float)})
    print(f"  PSO{k}: pump rows {n0}, exact duplicates removed {n0 - len(u)}")
    s = features(s, cg.sort_values(["id", "t"], kind="stable"), pu.sort_values(["id", "t"], kind="stable"))
    return s


def load_all(D3, D4):
    d = pd.concat([load_trial(D3, 3), load_trial(D4, 4)], ignore_index=True)
    d = d.sort_values(["id", "S"], kind="stable").reset_index(drop=True)
    return d


# ---------- models ----------
def person_folds(pid, k, seed):
    """Fold of each row; whole persons are assigned to folds."""
    u = np.unique(pid)
    perm = np.random.default_rng(seed).permutation(len(u))
    f_of = np.empty(len(u), int)
    f_of[perm] = np.arange(len(u)) % k
    return f_of[np.searchsorted(u, pid)]


def design(ctx, tr, kind):
    """Median-impute and add missing indicators using training rows only; standardise on training rows."""
    F, MI, SP, _ = ctx
    med = np.nanmedian(F[tr], axis=0)
    X = np.where(np.isnan(F), med, F)
    lo, hi = np.percentile(X[tr][:, :NC], [1, 99], axis=0)  # winsorise continuous predictors (training rows)
    X[:, :NC] = np.clip(X[:, :NC], lo, hi)
    if kind.startswith("gb"):
        return np.hstack([X, MI])
    Z = SP if kind == "bed" else np.hstack([SP, X, X[:, :NC] ** 2, MI])
    mu, sd = Z[tr].mean(0), Z[tr].std(0)
    sd[sd == 0] = 1
    return (Z - mu) / sd


def ridge(Z, y, a):
    mu = y.mean()
    return np.linalg.solve(Z.T @ Z + a * np.eye(Z.shape[1]), Z.T @ (y - mu)), mu


def pick_alpha(ctx, y, tr, kind):
    """Penalty chosen by inner 5-fold person-level CV inside the training rows."""
    fo = person_folds(ctx[3][tr], 5, 7)
    err = np.zeros(len(ALPHAS))
    for k in range(5):
        itr, ite = tr[fo != k], tr[fo == k]
        Z = design(ctx, itr, kind)
        for j, a in enumerate(ALPHAS):
            b, mu = ridge(Z[itr], y[itr], a)
            err[j] += ((Z[ite] @ b + mu - y[ite]) ** 2).sum()
    return ALPHAS[err.argmin()]


# gradient boosting: "gbm" for m(x) (outcome), "gbe" for the effect sensitivity (fixed, conservative: psi is very noisy)
GBP = {"gbm": dict(max_iter=200, max_depth=3, min_samples_leaf=30),
       "gbe": dict(max_iter=100, max_depth=2, min_samples_leaf=200)}


def cross_fit(ctx, y, folds, kind, alpha=None, iters=0):
    pred = np.zeros(len(y))
    for k in np.unique(folds):
        tr, te = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        if kind == "const":
            pred[te] = y[tr].mean()
        elif kind.startswith("gb"):
            X = design(ctx, tr, kind)
            cfg = dict(GBP[kind], learning_rate=0.05, random_state=0)
            if iters:
                cfg["max_iter"] = iters
            pred[te] = HistGradientBoostingRegressor(**cfg).fit(X[tr], y[tr]).predict(X[te])
        else:
            a = alpha if alpha is not None else pick_alpha(ctx, y, tr, kind)
            Z = design(ctx, tr, kind)
            b, mu = ridge(Z[tr], y[tr], a)
            pred[te] = Z[te] @ b + mu
    return pred


def _m_job(a):
    ctx, y, fo, (kind, alpha, iters) = a
    return cross_fit(ctx, y, fo, kind, alpha, iters)


def _eff_job(a):
    ctx, psi, fo, specs = a
    return {name: cross_fit(ctx, psi, fo, kind, alpha, iters) for name, kind, alpha, iters in specs}


def estimate(ctx, Y, A, mapf, reps, mcfg, specs):
    """m(x) cross-fitted ignoring A (averaged over fold assignments); psi; effect models averaged over assignments."""
    pid = ctx[3]
    folds = [person_folds(pid, K, 100 + r) for r in range(reps)]
    m = np.mean(mapf(_m_job, [(ctx, Y, f, mcfg) for f in folds]), axis=0)
    psi = (Y - m) * (A - 0.5) / 0.25
    outs = mapf(_eff_job, [(ctx, psi, f, specs) for f in folds])
    tau = {name: np.mean([o[name] for o in outs], axis=0) for name, *_ in specs}
    return psi, tau


# ---------- tests ----------
def gain(psi, new, old):
    """Per-night gain of the new prediction over the old one (positive = new is better)."""
    return (psi - old) ** 2 - (psi - new) ** 2


def person_test(g, pid):
    pm = pd.Series(g).groupby(pid).mean().to_numpy()
    n = len(pm)
    se = pm.std(ddof=1) / np.sqrt(n)
    t = pm.mean() / se
    return pm.mean(), se, t, stats.t.sf(t, n - 1)


def shuffle_within(A, pid, seed):
    perm = np.lexsort((np.random.default_rng(seed).random(len(A)), pid))
    return A[perm]


TESTS = [("A FULL vs CONSTANT", "FULL", "CONST"), ("B FULL vs BEDTIME", "FULL", "BED"),
         ("BEDTIME vs CONSTANT", "BED", "CONST"), ("GB vs CONSTANT (A sens.)", "GB", "CONST"),
         ("GB vs BEDTIME (B sens.)", "GB", "BED")]


def report(ctx, psi, tau):
    pid = ctx[3]
    m, se, t, p = person_test(psi, pid)
    print(f"  mean effect (psi) {m:+.3f} (SE over people {se:.3f})")
    p_out = {}
    for name, new, old in TESTS:
        m_, se_, t_, p_ = person_test(gain(psi, tau[new], tau[old]), pid)
        p_out[name] = p_
        print(f"  {name:<26} gain {m_:+.4f}  SE {se_:.4f}  t {t_:+.2f}  one-sided p {p_:.4f}")
    print("  SD of predicted effect: " + ", ".join(f"{k} {tau[k].std():.3f}" for k in tau))
    return p_out


# ---------- modes ----------
def run_main(d, ctx, A, pool, real):
    label = "TRUE A (--real)" if real else f"A SHUFFLED within person (seed {SEED}); true labels not used"
    print(f"Main run. {label}. Reps {REPS}, folds {K}.")
    for m in OUT:
        t = time.time()
        print(f"\n== {OUT[m]}  [{m}]")
        Y = d[m].to_numpy(float)
        psi, tau = estimate(ctx, Y, A, pool.map, REPS, ("gbm", None, 0), MAIN_SPECS)
        print(f"  people {ctx[3].max() + 1}, nights {len(Y)}, ON share after the valid-night filter "
              f"{A.mean():.4f} (randomisation was 1:1; validity differs slightly by arm)")
        p = report(ctx, psi, tau)
        if m == "low":
            print(f"  B gate (primary, p<=0.05): {'PASS' if p['B FULL vs BEDTIME'] <= 0.05 else 'FAIL'}")
        print(f"  runtime {time.time() - t:.1f}s")


def null_job(a):
    seed, d, ctx, A_true = a
    pid = ctx[3]
    A = shuffle_within(A_true, pid, seed)
    ident = lambda f, xs: list(map(f, xs))
    row = []
    for m in OUT:
        psi, tau = estimate(ctx, d[m].to_numpy(float), A, ident, 3, ("gbm", None, 50), FAST_SPECS)
        row += [person_test(gain(psi, tau["FULL"], tau["CONST"]), pid)[3],
                person_test(gain(psi, tau["FULL"], tau["BED"]), pid)[3]]
    return row


def run_null(d, ctx, A_true, pool, n_shuf):
    res = np.array(pool.map(null_job, [(s, d, ctx, A_true) for s in range(n_shuf)]))
    print(f"Null check: {n_shuf} shuffles of A within person, fast setting (3 assignments, GB m with 50 trees, no GB sens.)")
    for j, name in enumerate(["A low", "B low", "A mean", "B mean"]):
        p = np.sort(res[:, j])
        print(f"  {name:<7} min {p[0]:.3f}  median {np.median(p):.3f}  share p<=0.05 {np.mean(p <= 0.05):.3f}  "
              f"share p<=0.01 {np.mean(p <= 0.01):.3f}")
    print("  sorted p (B low): " + " ".join(f"{x:.3f}" for x in np.sort(res[:, 1])))


def power_job(a):
    sd, j, d, ctx, A_true = a
    pid = ctx[3]
    A = shuffle_within(A_true, pid, 1000 + j)
    Y = d.low.to_numpy(float)
    z = lambda v: (lambda w: (w - w.mean()) / w.std())(np.where(np.isnan(v), np.nanmedian(v), v))
    s = z(d.iob.to_numpy(float)) + z(d.slope.to_numpy(float))
    s = (s - s.mean()) / s.std()  # planted effect: SD in percentage points, centred on zero
    e = sd * s
    Yn = np.clip(Y + A * e, 0, 100)
    realised = (Yn - Y)[A == 1].std()
    ident = lambda f, xs: list(map(f, xs))
    psi, tau = estimate(ctx, Yn, A, ident, 3, ("full", 30.0, 0), FAST_SPECS)
    pA = person_test(gain(psi, tau["FULL"], tau["CONST"]), pid)[3]
    pB = person_test(gain(psi, tau["FULL"], tau["BED"]), pid)[3]
    return sd, pA, pB, realised, sd


def run_power(d, ctx, A_true, pool, n_ds=200):
    sds = [0, 1, 2, 3, 5]
    jobs = [(sd, j, d, ctx, A_true) for sd in sds for j in range(n_ds)]
    res = pool.map(power_job, jobs, chunksize=4)
    print(f"Planted-effect sensitivity, primary outcome, shuffled A, {n_ds} datasets per SD. "
          "m(x) refitted per dataset as ridge (alpha 30); effect models ridge; 3 fold assignments.")
    print("  planted SD (pp) | datasets | pass rate B (p<=0.05) | pass rate A | realised SD on ON nights after clipping")
    for sd in sds:
        r = np.array([x[1:] for x in res if x[0] == sd])
        print(f"  {sd:>15} | {len(r):>8} | {np.mean(r[:, 1] <= 0.05):>21.3f} | {np.mean(r[:, 0] <= 0.05):>11.3f} | "
              f"{np.mean(r[:, 2]):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pso3")
    ap.add_argument("pso4")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--power", action="store_true")
    ap.add_argument("--null", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    d = load_all(a.pso3, a.pso4)
    N, n = d.id.nunique(), len(d)
    assert (N, n) == (126, 5298), (N, n)
    print(f"Loaded: people {N}, nights {n}, timestamp checks passed {CHECKS[0]}, load {time.time() - t0:.1f}s")
    F = d[PRED].to_numpy(float)
    assert not np.isnan(d.bed.to_numpy()).any()
    miss = np.isnan(F).any(0)
    MI = np.isnan(F[:, miss]).astype(float)
    SP = SplineTransformer(degree=3, n_knots=5, knots="quantile", extrapolation="constant").fit_transform(F[:, :1])
    pid = pd.factorize(d.id)[0]
    assert np.all(np.diff(pid) >= 0)
    ctx = (F, MI, SP, pid)
    A_true = d.on.to_numpy(float)
    print("Missingness per predictor: " + ", ".join(f"{k} {v:.3f}" for k, v in zip(PRED, np.isnan(F).mean(0))))
    with Pool(4) as pool:
        if a.null:
            run_null(d, ctx, A_true, pool, a.null)
        elif a.power:
            if a.real:
                raise SystemExit("--power is for shuffled A only")
            run_power(d, ctx, A_true, pool)
        else:
            A = A_true if a.real else shuffle_within(A_true, pid, SEED)
            run_main(d, ctx, A, pool, a.real)
    print(f"Total runtime {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
