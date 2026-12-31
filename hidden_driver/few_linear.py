"""Only the least-squares arms of PLAN_FEW.md, on all 30 worlds. If lin_2 is already below 0.5 in a shape, the lowest of
the simple arms is too, and the network arms cannot change the decision."""
import pandas as pd
import arms, few
rows = []
for shape in few.SHAPES:
    for k in (0.5, 1.0, 1.5):
        for seed in range(301, 306):
            w = arms.make_world(shape, k, seed)
            rw = arms.randomised_world(w, 6, seed)
            for n in (1, 2, 3, 6):
                for fam, m in (("lin", few.fit_lin(rw, n)), ("linres", few.fit_linres(w, rw, n))):
                    s = few.score_model(m, w)
                    rows.append(dict(shape=shape, strength=k, seed=seed, arm=fam, n=n, **s))
d = pd.DataFrame(rows)
d.to_csv("few_linear.csv", index=False)
print(d.pivot_table(index=["arm", "n"], columns="shape", values=["err_in", "err_out"], aggfunc="median").round(3))
