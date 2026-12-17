"""G2F analysis (PREREG_v4_2.md section 4.1): per-fold JSONs of w42_g2f.py -> out_v42/summary_g2f.json in the decide_v4_2 schema.
Run only after every G2F fold has finished. Prints nothing but status.

usage: python3 -I w42_g2f_analyze.py [--dir out_v42/g2f] [--smoke]

Inference. Delta = pooled mean per-pair (loss_PI-UN - loss_comparator) (negative favours PI-UN). Per repetition r the 5 folds
are pooled (every environment once). Two-way (location x year) pigeonhole bootstrap, 2000 resamples, seed 7: each sampled
environment enters with multiplicity (location count) x (year count); environments with weight 0 drop out of that resample.
p_r = (1 + #{b : Delta*_b - Delta <= Delta}) / (B + 1) (recentred null); reported p = max over the 5 repetitions.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decide_v4_2 as DEC  # noqa: E402

B_BOOT, BOOT_SEED = 2000, 7


def pigeonhole_weights(loc, year, B, rng):
    ul, li = np.unique(loc, return_inverse=True)
    uy, yi = np.unique(year, return_inverse=True)
    cl = np.stack([np.bincount(rng.integers(0, len(ul), len(ul)), minlength=len(ul)) for _ in range(B)])
    cy = np.stack([np.bincount(rng.integers(0, len(uy), len(uy)), minlength=len(uy)) for _ in range(B)])
    return cl[:, li] * cy[:, yi]


def env_cluster_weights(n_env, B, rng):
    return np.stack([np.bincount(rng.integers(0, n_env, n_env), minlength=n_env) for _ in range(B)])


def boot_p(num, den, loc, year, rng, B=B_BOOT, kind="twoway"):
    """num_e = sum over pairs of e of the loss difference, den_e = number of pairs. Returns (p, Delta)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    stat = num.sum() / den.sum()
    Wt = pigeonhole_weights(loc, year, B, rng) if kind == "twoway" else env_cluster_weights(len(num), B, rng)
    ok = (Wt @ den) > 0
    sb = (Wt[ok] @ num) / (Wt[ok] @ den)
    return float((1 + np.sum(sb - stat <= stat)) / (ok.sum() + 1)), float(stat)


def load(dirn, pattern):
    return sorted((json.load(open(f)) for f in glob.glob(f"{dirn}/{pattern}.json")), key=lambda r: r["idx"])


def fold_metrics(r):
    E = r["envs"]
    n = sum(e["n"] for e in E)
    R = {}
    for arm in E[0]["sums"]:
        if arm.startswith("sub20_"):
            continue
        if all(arm in e["sums"] for e in E):
            R[arm] = sum(e["sums"][arm] for e in E) / n
    floor = sum(e["floor"] for e in E) / n
    den = R["blind"] - floor
    share = {k: 100 * (R["blind"] - v) / den for k, v in R.items()}
    return dict(risk=R, share=share, floor=floor, denominator=den, n_pairs=n)


def env_table(rs, arm, cmp_, margin_arm=None, margin=0.0):
    num, den, loc, yr = [], [], [], []
    for r in rs:
        for e in r["envs"]:
            if arm not in e["sums"] or cmp_ not in e["sums"]:
                continue
            v = e["sums"][arm] - e["sums"][cmp_]
            if margin:
                v -= margin * (e["sums"]["blind"] - e["floor"])
            num.append(v); den.append(e["n"]); loc.append(e["loc"]); yr.append(e["year"])
    return np.array(num), np.array(den), np.array(loc), np.array(yr)


def rep_p(rs, arm, cmp_, margin=0.0, kind="twoway"):
    rng = np.random.default_rng(BOOT_SEED)
    ps, stats = [], []
    for rep in range(5):
        sub = [r for r in rs if r["idx"] // 5 == rep]
        if not sub:
            continue
        num, den, loc, yr = env_table(sub, arm, cmp_, margin=margin)
        p, s = boot_p(num, den, loc, yr, rng, kind=kind)
        ps.append(p); stats.append(s)
    return (max(ps) if ps else float("nan")), ps, stats


def pair_summary(rs, with_secondaries):
    if len(rs) != DEC.G_FOLDS:
        raise SystemExit(f"expected {DEC.G_FOLDS} cf folds, found {len(rs)}")
    fm = [fold_metrics(r) for r in rs]
    folds = [dict(oracle_share=f["share"]["oracle"], un_share=f["share"]["pi_un"], sr_share=f["share"]["shrunk_reuse"],
                  un_risk=f["risk"]["pi_un"], sr_risk=f["risk"]["shrunk_reuse"]) for f in fm]
    p_sr, ps_sr, st_sr = rep_p(rs, "pi_un", "shrunk_reuse")
    p_bl, ps_bl, _ = rep_p(rs, "pi_un", "blind")
    p_hh, ps_hh, _ = rep_p(rs, "pi_un", "hh_mean", margin=0.01)
    out = dict(folds=folds, p_sr=p_sr, p_blind=p_bl, p_hh_noninf=p_hh,
               kn_beats_sr_folds=int(sum(f["risk"]["kn_lid"] < f["risk"]["shrunk_reuse"] for f in fm)))
    rep = dict(p_by_rep=dict(sr=ps_sr, blind=ps_bl, hh=ps_hh), delta_sr_by_rep=st_sr,
               p_env_cluster_sr=rep_p(rs, "pi_un", "shrunk_reuse", kind="env")[0],
               mean_share={k: float(np.mean([f["share"][k] for f in fm])) for k in fm[0]["share"]},
               mean_risk={k: float(np.mean([f["risk"][k] for f in fm])) for k in fm[0]["risk"]},
               mean_denominator=float(np.mean([f["denominator"] for f in fm])),
               mean_floor=float(np.mean([f["floor"] for f in fm])),
               guar_covered_folds={k: int(sum(r["guar"][k]["covered"] for r in rs)) for k in ("pi_un", "kn_lid")},
               widths_median={k: float(np.median([r["widths_median"][k] for r in rs if k in r["widths_median"]]))
                              for k in ("un1", "un2")},
               lid_un_empty=int(sum(r["counts"]["sec_lid_un_empty"] for r in rs)),
               het_rel_var=[r["het"]["rel_var"] for r in rs],
               strat_sub20_gain=float(np.mean([sum(e["sums"].get("sub20_pi_un", 0) - e["sums"].get("sub20_pi_un_strat", 0)
                                                    for e in r["envs"]) / max(sum(e["n_sub20"] for e in r["envs"]), 1) for r in rs])),
               solver=[r["solver"] for r in rs])
    if with_secondaries:
        p_q1, ps_q1, _ = rep_p(rs, "pi_un", "pi_un_q1")
        out["feat"] = dict(folds_beats_q1=int(sum(f["risk"]["pi_un"] < f["risk"]["pi_un_q1"] for f in fm)), p_q1=p_q1)
        p_ni, ps_ni, _ = rep_p(rs, "pi_un", "shrunk_reuse", margin=DEC.G_NI_MARGIN / 100)
        out["noninf"] = dict(p_ni=p_ni)
        out["homosk_folds"] = int(sum(r["het"]["homosk"] for r in rs))
        p_sec, _, _ = rep_p(rs, "sec_pi_un", "shrunk_reuse")
        out["sec"] = dict(folds_beats_sr=int(sum(f["risk"]["sec_pi_un"] < f["risk"]["shrunk_reuse"] for f in fm)), p_sr=p_sec)
        rep["p_by_rep"].update(q1=ps_q1, ni=ps_ni)
    return out, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/home/user/world_models/strengthen/out_v42/g2f")
    ap.add_argument("--out", default="/home/user/world_models/strengthen/out_v42/summary_g2f.json")
    ap.add_argument("--allow-partial", action="store_true", help="smoke tests only")
    a = ap.parse_args()
    if a.allow_partial:
        DEC.G_FOLDS = len(load(a.dir, "main_p1_cf_*"))
    p1, rep1 = pair_summary(load(a.dir, "main_p1_cf_*"), True)
    if a.allow_partial and not glob.glob(f"{a.dir}/main_p2_cf_*.json"):
        p2, rep2 = dict(p1), rep1
    else:
        p2, rep2 = pair_summary(load(a.dir, "main_p2_cf_*"), False)
    for split in ("loyo", "lolo"):
        rs = load(a.dir, f"main_p1_{split}_*")
        p1[split] = [dict(un_share=fold_metrics(r)["share"]["pi_un"], sr_share=fold_metrics(r)["share"]["shrunk_reuse"]) for r in rs]
    cold = load(a.dir, "cold_p1_cf_*")
    p1["cold"] = dict(p_sr=rep_p(cold, "pi_un", "shrunk_reuse")[0] if cold else float("nan"))
    if not a.allow_partial:
        if len(p1["loyo"]) != 8 or len(p1["lolo"]) != 45 or len(cold) != 25:
            raise SystemExit(f"incomplete robustness folds: loyo {len(p1['loyo'])}, lolo {len(p1['lolo'])}, cold {len(cold)}")
    json.dump(dict(pair1=p1, pair2=p2, reported=dict(pair1=rep1, pair2=rep2)), open(a.out, "w"), indent=1, default=float)
    print("summary_g2f written", a.out)


if __name__ == "__main__":
    main()
