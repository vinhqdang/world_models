"""Exploratory follow-up to pso_nights.py, written AFTER seeing the primary result. Not pre-specified.

Asks whether the winning model predicts which NIGHT benefits or only which PERSON: splits the predicted
effect into a person mean and a within-person part, and tests the full model against one built only from
predictors that are constant within a person (trial, and the person's pre-randomisation hypoglycaemia and
glucose variability).
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

import pso_nights as pn

PERSON_ONLY = ["pre_low", "pre_sd", "trial4"]  # constant within a person and trial


def main():
    d = pn.load_all(sys.argv[1], sys.argv[2])
    F = d[pn.PRED].to_numpy(float)
    miss = np.isnan(F).any(0)
    SP = pn.SplineTransformer(degree=3, n_knots=5, knots="quantile", extrapolation="constant").fit_transform(F[:, :1])
    pid = pd.factorize(d.id)[0]
    ctx = (F, np.isnan(F[:, miss]).astype(float), SP, pid)
    A, Y = d.on.to_numpy(float), d.low.to_numpy(float)
    specs = [("CONST", "const", None, 0), ("BED", "bed", None, 0), ("FULL", "full", None, 0)]
    with Pool(4) as pool:
        psi, tau = pn.estimate(ctx, Y, A, pool.map, pn.REPS, ("gbm", None, 0), specs)
        t = tau["FULL"]
        pm = pd.Series(t).groupby(pid).transform("mean").to_numpy()
        print(f"SD of the full model's predicted effect {t.std():.3f} pp "
              f"= between people {pm.std():.3f} + within person {(t - pm).std():.3f}")
        print(f"  share of its variance that is within person: {(t - pm).var() / t.var():.3f}")
        print(f"  nights {len(t)}, people {pid.max() + 1}; predicted effect range {t.min():+.2f} to {t.max():+.2f}")

        # person-only comparison: same machinery, design restricted to within-person-constant predictors
        F2 = d[PERSON_ONLY].to_numpy(float)
        pn.NC = 2  # pre_low, pre_sd are continuous; trial4 is binary
        ctx2 = (F2, np.zeros((len(F2), 0)), np.zeros((len(F2), 1)), pid)
        folds = [pn.person_folds(pid, pn.K, 100 + r) for r in range(pn.REPS)]
        outs = pool.map(pn._eff_job, [(ctx2, psi, f, [("PERSON", "full", None, 0)]) for f in folds])
    tau["PERSON"] = np.mean([o["PERSON"] for o in outs], axis=0)
    print(f"  SD of the person-only model's predicted effect {tau['PERSON'].std():.3f} pp")
    for name, new, old in [("FULL vs PERSON-ONLY", "FULL", "PERSON"), ("PERSON-ONLY vs CONSTANT", "PERSON", "CONST"),
                           ("FULL vs BEDTIME (repeat)", "FULL", "BED")]:
        m, se, tt, p = pn.person_test(pn.gain(psi, tau[new], tau[old]), pid)
        print(f"  {name:<26} gain {m:+.4f}  SE {se:.4f}  t {tt:+.2f}  one-sided p {p:.4f}")


if __name__ == "__main__":
    main()
