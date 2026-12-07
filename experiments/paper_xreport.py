"""POST-HOC / EXPLORATORY report (X1-X4), NOT PRE-REGISTERED: writes results/paper/X.md and X.json.
Same bootstrap as the other reports (paper_common.result_for / paper_report.cell_block: 2000 whole-parent x fit-seed paired resamples,
seed 2026). Original arms are read from the pre-registered raw files (r1/r2/r3 prefixes), new arms from x2_* / x4_* raw files."""
import sys
sys.path.insert(0, "/home/user/world_models/experiments")
from paper_common import *
from paper_report import md_table, dstr, fmt, cell_block
import re

CELLS = [("E1o_P", "r2"), ("E2o_P", "r2"), ("E3o_P", "r2"), ("SEALED", "r2"), ("E2o_rd", "r2"), ("fetch_iid50", "r3"),
         ("hand_affine100", "r3"), ("cup_iid50", "r3"), ("hand_iid50", "r3"), ("E1o_G", "r2"), ("E2o_G", "r2"), ("E3o_G", "r2")]
NEW = ["hh_binned_nug_rR", "rc_eb_gmm_r4", "rc_eb_gmm_b4"]
TOP = 5


def seed_files(prefix, name):
    fs = sorted(glob.glob(f"{RAWP}/{prefix}_{name}_s[0-9].json"))
    return {int(re.search(r"_s(\d+)\.json", f).group(1)): f for f in fs}


def new_losses(prefix, name, arm, g):
    """{seed: per-parent loss} of a post-hoc arm."""
    out = {}
    for s, f in seed_files(prefix, name).items():
        L = json.load(open(f))["losses"]
        if arm in L:
            out[s] = np.asarray(L[arm][g], float)
    return out


def stack(d, seeds):
    return np.stack([d[s] for s in seeds])


def tail(eb, hh):
    """per-seed statistics as in paper_cf/make_artifacts.py tail_stats: loss ratio EB/HH, share of EB loss from the worst 5 parents."""
    ratio = [e.mean() / h.mean() for e, h in zip(eb, hh)]
    top_e = [np.sort(e)[-TOP:].sum() / e.sum() for e in eb]
    return dict(ratio=ratio, top_e=top_e, n_gt1=int(sum(r > 1 for r in ratio)))


def main():
    md = ["# X: post-hoc / exploratory supplementary experiments (NOT part of the pre-registered protocol)\n",
          "**Status: post-hoc, exploratory, not pre-registered.** Added after the referee report (internal/REVIEW_round1.md findings B10, I12, I7). "
          "Nothing in the pre-registered arms, cells, raw files or reports R0-R6 was changed; new arms use new raw prefixes (x1_*, x2_*, x4_*) "
          "and code in cwk/posthoc.py, experiments/paper_x1.py, paper_x2.py, paper_x4.py, paper_xqueue.py. Same data, fit seeds and "
          "evaluation populations as the original runs (paired). Bootstrap: 2000 whole-parent x fit-seed resamples, seed 2026. "
          "Reproduction check: re-running hh_binned_nug and rc_eb_gmm for E1o_P seed 0 through the new runner gives per-parent losses "
          "identical to the pre-registered raw file (max abs difference 0.0).\n"]
    js = {"status": "post-hoc, exploratory, not pre-registered"}
    # ------------------------------------------------------------------ X1
    p = f"{RAWP}/x1_summary.json"
    if os.path.exists(p):
        x1 = json.load(open(p))
        js["X1"] = x1
        lin = x1["lin"]
        md += ["\n## X1. Quadrature convergence of the R2c validation on E1o_P (finding I12)\n",
               f"R^2 (%) of the grid quadrature of the exact posterior mean, linearised map only (quad_lin), on the same {lin['parents']} parents "
               f"as R2c, against oracle_struct_bayes* = {lin['struct_bayes']:.2f}. Kernel width h = f * (2/grid) * mean row-sum|J| (f = 0.5 is R2c; "
               "smaller f = narrower kernel). Grid 11, f = 0.5 reproduces the R2c value 91.98 exactly.\n"]
        grids = sorted({int(k.split("_")[0][1:]) for k in lin["quad_lin"]})
        rows = []
        for g in grids:
            rows.append([g, lin["points"][str(g)]] + [f"{lin['quad_lin'][f'g{g}_f{f}']:.2f}" if f"g{g}_f{f}" in lin["quad_lin"] else "n/a" for f in (0.5, 0.25, 0.125)])
        md += md_table(["grid", "points / parent", "f = 0.5", "f = 0.25", "f = 0.125"], rows)
        sim = x1.get("sim")
        if sim:
            md += [f"\nFull-simulation quadrature (quad_sim) at grid {sim['grid']} on the first {sim['parents']} parents "
                   f"(of 64; {sim['seconds'] / 3600:.2f} h CPU); oracle_struct_bayes* on these parents = {sim['struct_bayes']:.2f}; "
                   f"grid-11 quad_lin f = 0.5 on the same parents = {sim['quad_lin_11_f0p5']:.2f}.\n"]
            md += md_table(["f", "quad_sim (grid 21)", "quad_lin (grid 21, same points)"],
                           [[f, f"{sim['quad_sim'][f'f{f}']:.2f}", f"{sim['quad_lin_same_points'][f'f{f}']:.2f}"] for f in (0.5, 0.25, 0.125)])
    else:
        md.append("\n## X1\n_not run / incomplete_\n")
    # ------------------------------------------------------------------ X2 / X3
    md += ["\n## X2 / X3. HH with the true rank, EB with the HH rank, EB within context bins (findings B10)\n",
           "Arms (all post-hoc): `hh_binned_nug_rR` = hh_binned_nug with lift rank = true R of the cell (the rank rc_eb_gmm uses; R = max(number of "
           "drivers, 2)); `rc_eb_gmm_r4` = rc_eb_gmm with HH lift rank 4 (instead of R; everything else identical: Ks (16, 32), 2 restarts, 3000 steps); "
           "`rc_eb_gmm_b4` = rc_eb_gmm fitted separately within 4 context bins (HH binning: k-means on the first 8 principal components of the "
           "context, bin-wise lift rank R, Ks = (16,), 2 restarts; bins without evaluation parents are not fitted). "
           "Where the true R is 4 (E3o_P, SEALED, E3o_G), rank R = rank 4 and `hh_binned_nug_rR`, `rc_eb_gmm_r4` coincide with the originals "
           "(skipped). Differences are in R^2 points, positive = first arm better, paired 95% bootstrap intervals.\n"]
    js["X23"] = {}
    summ = []
    for name, tag in CELLS:
        cell, res = result_for(name, tag, n_seeds=3 if name == 'E2o_rd' else 5)
        if res is None:
            md.append(f"\n_{name}: original results unavailable_\n")
            continue
        g = cell.primary
        ev = res.ev[g]
        R = max(int(cell.r or 3), 2)
        d = dict(R=R, seeds={})
        rows, drows = [], []
        Lorig = {a: res.L[g][a] for a in ("hh_binned_nug", "rc_eb_gmm")}
        have = {}
        for a in NEW:
            have[a] = new_losses("x2", name, a, g)
        md.append(f"\n### {name} (true R = {R}; primary group {g})\n")
        avail = {a: sorted(v) for a, v in have.items() if v}
        if not avail:
            md.append("_no post-hoc arm completed for this cell_\n")
            continue
        seed_sets = {a: s for a, s in avail.items()}
        for a, s in seed_sets.items():
            d["seeds"][a] = s
        # pooled R^2: originals on all 5 seeds, post-hoc arms on the seeds that finished
        rows.append(["hh_binned_nug (original, rank 4)", str(ev.n_seeds), fmt(res.r2(g, "hh_binned_nug"))])
        rows.append(["rc_eb_gmm (original, rank R)", str(ev.n_seeds), fmt(res.r2(g, "rc_eb_gmm"))])
        out = {"hh_binned_nug": res.r2(g, "hh_binned_nug"), "rc_eb_gmm": res.r2(g, "rc_eb_gmm")}
        evs = {}
        for a, s in seed_sets.items():
            evs[a] = M.Evaluator(res.ev[g].truth, cell.pop["weights"], res.ev[g].coords, n_seeds=len(s)) if len(s) != ev.n_seeds else ev
            r = evs[a].r2(stack(have[a], s))
            out[a] = r
            rows.append([a + " (post-hoc)", str(len(s)), fmt(r)])
        md += md_table(["arm", "seeds", "R^2 % [95% CI]"], rows)

        def pair(a, b_name, b_losses_fn):
            """a (post-hoc) minus an original / other arm, on the seeds of a."""
            s = seed_sets[a]
            La = stack(have[a], s)
            Lb = b_losses_fn(s)
            return evs[a].diff(La, Lb)
        orig_sel = lambda arm: (lambda s: Lorig[arm][s])
        comp = []
        if "hh_binned_nug_rR" in seed_sets:
            comp.append(("hh_binned_nug_rR - hh_binned_nug (rank R vs 4 for HH)", pair("hh_binned_nug_rR", None, orig_sel("hh_binned_nug")), "hh_binned_nug_rR"))
        if "rc_eb_gmm_r4" in seed_sets:
            comp.append(("rc_eb_gmm_r4 - rc_eb_gmm (EB rank 4 vs R)", pair("rc_eb_gmm_r4", None, orig_sel("rc_eb_gmm")), "rc_eb_gmm_r4"))
        if "rc_eb_gmm_b4" in seed_sets:
            comp.append(("rc_eb_gmm_b4 - rc_eb_gmm (binned vs global EB)", pair("rc_eb_gmm_b4", None, orig_sel("rc_eb_gmm")), "rc_eb_gmm_b4"))
        # EB - HH headroom under matched settings
        def eb_hh(eb_a, hh_a, label):
            sa = set(seed_sets.get(eb_a, range(ev.n_seeds)) if eb_a in seed_sets else range(ev.n_seeds))
            sb = set(seed_sets.get(hh_a, range(ev.n_seeds)) if hh_a in seed_sets else range(ev.n_seeds))
            s = sorted(sa & sb)
            if not s:
                return None
            Leb = stack(have[eb_a], s) if eb_a in have else Lorig[eb_a][s]
            Lhh = stack(have[hh_a], s) if hh_a in have else Lorig[hh_a][s]
            e = ev if len(s) == ev.n_seeds else M.Evaluator(ev.truth, cell.pop["weights"], ev.coords, n_seeds=len(s))
            return (label, e.diff(Leb, Lhh), None)
        trio = [("rc_eb_gmm", "hh_binned_nug", "ORIGINAL: EB(rank R) - HH(rank 4)")]
        if R != 4:
            trio += [("rc_eb_gmm", "hh_binned_nug_rR", "EB(rank R) - HH(rank R)  [matched rank R]"),
                     ("rc_eb_gmm_r4", "hh_binned_nug", "EB(rank 4) - HH(rank 4)  [matched rank 4]")]
        trio += [("rc_eb_gmm_b4", "hh_binned_nug", "EB binned(4 bins) - HH binned(8 bins, rank 4)")]
        if R != 4:
            trio += [("rc_eb_gmm_b4", "hh_binned_nug_rR", "EB binned(4 bins) - HH(rank R)")]
        for eb_a, hh_a, label in trio:
            if (eb_a in have and not have[eb_a]) or (hh_a in have and not have[hh_a]):
                continue
            q = eb_hh(eb_a, hh_a, label)
            if q:
                comp.append(q)
        md += ["\nPaired differences (R^2 points, [95% CI]):\n"] + md_table(["comparison", "difference"], [[c[0], dstr(c[1])] for c in comp])
        d["R2"] = {a: dict(r2=100 * v["r2"], ci95=[100 * v["ci95"][0], 100 * v["ci95"][1]]) for a, v in out.items()}
        d["diffs"] = {c[0]: dict(diff=100 * c[1]["diff"], ci95=[100 * c[1]["ci95"][0], 100 * c[1]["ci95"][1]]) for c in comp}
        # tail statistics of the EB arms
        trows, d["tail"] = [], {}
        for a in ("rc_eb_gmm", "rc_eb_gmm_r4", "rc_eb_gmm_b4"):
            if a != "rc_eb_gmm" and a not in seed_sets:
                continue
            s = seed_sets[a] if a in seed_sets else list(range(ev.n_seeds))
            EBl = [have[a][i] for i in s] if a in have else [Lorig["rc_eb_gmm"][i] for i in s]
            for hh_a in ("hh_binned_nug", "hh_binned_nug_rR"):
                if hh_a == "hh_binned_nug_rR" and (R == 4 or not have.get(hh_a)):
                    continue
                ss = [i for i in s if (hh_a not in have or i in have[hh_a])]
                if not ss:
                    continue
                HHl = [have[hh_a][i] if hh_a in have else Lorig[hh_a][i] for i in ss]
                EBs = [(have[a][i] if a in have else Lorig["rc_eb_gmm"][i]) for i in ss]
                t = tail(EBs, HHl)
                trows.append([a, hh_a, len(ss), f"{min(t['ratio']):.2f}--{max(t['ratio']):.2f}", f"{t['n_gt1']}/{len(ss)}",
                              f"{100 * np.mean(t['top_e']):.0f}"])
                d["tail"][f"{a}|{hh_a}"] = dict(ratio=[float(x) for x in t["ratio"]], top5_share_eb=[float(x) for x in t["top_e"]], seeds_gt1=t["n_gt1"])
        md += ["\nEB tail statistics (as in paper_cf/make_artifacts.py: per-seed EB/HH mean-loss ratio, number of seeds with ratio > 1, "
               "share of the EB arm's loss carried by its 5 worst parents, mean over seeds):\n"]
        md += md_table(["EB arm", "HH reference", "seeds", "EB/HH loss ratio (range)", "seeds > 1", "worst-5 share of EB loss (%)"], trows)
        js["X23"][name] = d
        summ.append((name, R, d))
    # summary table
    if summ:
        md += ["\n### Summary: EB - HH, original and rank-matched (R^2 points [95% CI])\n"]
        rows = []
        for name, R, d in summ:
            df = d.get("diffs", {})
            g_ = lambda k: dstr(dict(diff=df[k]["diff"] / 100, ci95=[x / 100 for x in df[k]["ci95"]])) if k in df else "n/a"
            rows.append([name, R, g_("ORIGINAL: EB(rank R) - HH(rank 4)"), g_("EB(rank R) - HH(rank R)  [matched rank R]"),
                         g_("EB(rank 4) - HH(rank 4)  [matched rank 4]"), g_("EB binned(4 bins) - HH binned(8 bins, rank 4)")])
        md += md_table(["cell", "R", "original EB - HH", "EB(R) - HH(R)", "EB(4) - HH(4)", "EB binned - HH binned"], rows)
    # ------------------------------------------------------------------ X4
    md += ["\n## X4. Direct estimate of the ceiling-decomposition terms (finding I7)\n",
           "`hh_binned_nug_exm` (post-hoc, privileged*) is hh_binned_nug with the SAME fitted kernel and nugget, evaluated about the EXACT conditional mean "
           "(parent mean over the draws of the opposite parity fold, as oracle_kernel*) instead of the learned mean. With one common linear rule L, "
           "mean term = R^2(hh_exm) - R^2(hh_binned_nug); kernel/remaining term = R^2(oracle_kernel*) - R^2(hh_exm). For comparison: the "
           "arm-difference reported in tab_ceiling, 'mean effect' = oracle_kernel* - oracle_kernel_lm* and 'kernel effect' = oracle_kernel_lm* - "
           "hh_binned_nug (R^2 points, [95% CI] paired).\n"]
    x4cells = [("E1o_P", "r2")] + [(n, "r1") for n in STAGE2_NINE]
    rows, js["X4"] = [], {}
    for name, tag in x4cells:
        cell, res = result_for(name, tag)
        if res is None:
            continue
        g = cell.primary
        ex = new_losses("x4", name, "hh_binned_nug_exm", g)
        if not ex:
            continue
        s = sorted(ex)
        evx = res.ev[g] if len(s) == 5 else M.Evaluator(res.ev[g].truth, cell.pop["weights"], res.ev[g].coords, n_seeds=len(s))
        Lx = stack(ex, s)
        Lh = res.L[g]["hh_binned_nug"][s]
        Lok = res.L[g]["oracle_kernel"]
        Lol = res.L[g]["oracle_kernel_lm"] if "oracle_kernel_lm" in res.L[g] else None
        mean_term = evx.diff(Lx, Lh)
        ker_term = evx.diff(Lok, Lx)
        row = [name, len(s), f"{100 * evx.r2(Lx)['r2']:.1f}", f"{100 * evx.r2(Lh)['r2']:.1f}", f"{100 * evx.r2(Lok)['r2']:.1f}", dstr(mean_term), dstr(ker_term)]
        dd = dict(seeds=len(s), r2_exm=100 * evx.r2(Lx)["r2"], r2_hh=100 * evx.r2(Lh)["r2"], r2_oracle_kernel=100 * evx.r2(Lok)["r2"],
                  mean_term=dict(diff=100 * mean_term["diff"], ci95=[100 * x for x in mean_term["ci95"]]),
                  kernel_term=dict(diff=100 * ker_term["diff"], ci95=[100 * x for x in ker_term["ci95"]]))
        if Lol is not None:
            me = evx.diff(Lok, Lol)
            ke = evx.diff(Lol, Lh)
            row += [dstr(me), dstr(ke)]
            dd.update(arm_mean_effect=dict(diff=100 * me["diff"], ci95=[100 * x for x in me["ci95"]]),
                      arm_kernel_effect=dict(diff=100 * ke["diff"], ci95=[100 * x for x in ke["ci95"]]))
        else:
            row += ["n/a", "n/a"]
        rows.append(row)
        js["X4"][name] = dd
    if rows:
        md += md_table(["cell", "seeds", "hh_exm* R^2", "hh_binned_nug R^2", "oracle_kernel* R^2", "mean term (hh_exm - hh_nug)",
                        "kernel term (oracle_kernel - hh_exm)", "tab_ceiling mean effect", "tab_ceiling kernel effect"], rows)
    else:
        md.append("_X4 not run / incomplete_\n")
    open(f"{PAPER}/X.md", "w").write("\n".join(md) + "\n")
    json.dump(js, open(f"{PAPER}/X.json", "w"), indent=1, default=float)
    print("\n".join(md))


if __name__ == "__main__":
    main()
