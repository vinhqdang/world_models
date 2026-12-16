"""G2 benchmark v2 analysis: every number of DESIGN_G2.md v2 Section 10 (E1/E1d tables, criteria margins with intervals).
Reads results2/err/*.npz (eval2.py) and writes results2/analysis_<scene>.json and results2/tables_<scene>.txt.
Usage: python analyze2.py [grav|drag|gravG3|...] [T=6000] [ckpt=6000]

Definitions (DESIGN_G2.md v2, Section 7):
  e_i(M)    per-context RMS error over the horizon in true radii
  X_c(M)    paired excess: median_i (e_i(M) - e_i(R-sim)), per seed; seed-averaged (mean over seeds)
  interval  90% hierarchical bootstrap: contexts resampled (shared across methods, paired), seeds resampled per method
  status    PASS if the 90% interval of the statistic lies on the passing side of the threshold, FAIL if it lies on the
            failing side, INC otherwise
"""
import os, sys, glob, json
import numpy as np
from train2 import RES2

ERR = os.path.join(RES2, "err")
CONDS = ["ID", "Z-", "Z+", "F-", "F+", "L-", "L+"]
SHIFT = CONDS[1:]
U_BASE = ["A0", "A0aug", "A0augp", "A2", "A2p", "P1", "P2"]
CAL_SI = ["B3", "B3p", "B4"]
TTS = ["tts", "ttsz"]                     # information-matched test-time striding (and zoom canonicalisation)
R = 1000


def load(scene, T, ck, test=None):
    """returns {predictor: {seed: {cond: per-context errors}}}; predictor = method or method-variant"""
    P = {}
    for f in sorted(glob.glob(os.path.join(ERR, f"{scene}_*_s*_T{T}_c{ck}{'@' + test if test else ''}.npz"))):
        base = os.path.basename(f)[:-4]
        if "@" in base and not test:
            continue
        m = base.split("_")[1]; seed = int(base.split("_s")[1].split("_")[0])
        z = np.load(f)
        for key in z.files:
            cond, var = key.split("|")
            if var == "b" or cond == "val" and var != "std":
                continue
            name = m if var == "std" else f"{m}-{var}"
            if cond == "val":
                P.setdefault(name, {}).setdefault(seed, {})["val"] = z[key]
                continue
            P.setdefault(name, {}).setdefault(seed, {})[cond] = z[key]
    return P


class Boot:
    def __init__(s, P, floor, rng):
        s.P, s.floor = P, floor
        n = len(floor["ID"])
        s.idx = {c: rng.integers(0, len(floor[c]), (R, len(floor[c]))) for c in CONDS}
        s.rng = rng
        s.cache = {}

    def X(s, name, c):
        """(point, reps[R]) of the seed-averaged paired excess."""
        key = (name, c)
        if key not in s.cache:
            seeds = sorted(s.P[name])
            D = np.stack([s.P[name][sd][c] - s.floor[c] for sd in seeds])            # (S, n)
            point = float(np.mean(np.median(D, 1)))
            med = np.median(D[:, s.idx[c]], -1)                                          # (S, R)
            pick = s.rng.integers(0, len(seeds), (R, len(seeds)))
            reps = med[pick, np.arange(R)[:, None]].mean(1)
            s.cache[key] = (point, reps, np.std(np.median(D, 1), ddof=1) if len(seeds) > 1 else np.nan)
        return s.cache[key]

    def best(s, names, c):
        names = [n for n in names if n in s.P and c in s.P[n][sorted(s.P[n])[0]]]
        pts = [s.X(n, c)[0] for n in names]
        reps = np.stack([s.X(n, c)[1] for n in names])
        return float(min(pts)), reps.min(0), names[int(np.argmin(pts))]


def ci(reps):
    return [float(np.quantile(reps, 0.05)), float(np.quantile(reps, 0.95))]


def status_le(point, reps, thr):
    lo, hi = ci(reps)
    return "PASS" if hi <= thr else ("FAIL" if lo > thr else "INC")


def analyze(scene="grav", T=6000, ck=6000, test=None, PI="pi"):
    rng = np.random.default_rng(12345)
    ref = np.load(os.path.join(ERR, f"ref_{test or scene}.npz")) if os.path.exists(os.path.join(ERR, f"ref_{test or scene}.npz")) \
        else np.load(os.path.join(ERR, f"ref_{scene}.npz"))
    floor = {c: ref[f"{c}|Rsim"] for c in CONDS}
    P = load(scene, T, ck, test)
    bt = Boot(P, floor, rng)
    out = {"scene": scene, "T": T, "ckpt": ck, "test": test, "seeds": {k: sorted(v) for k, v in P.items()}}
    # table
    tab = {}
    for name in sorted(P):
        row = {}
        for c in CONDS:
            if c not in P[name][sorted(P[name])[0]]:
                continue
            E = [float(np.median(P[name][sd][c])) for sd in sorted(P[name])]
            p90 = [float(np.quantile(P[name][sd][c], 0.9)) for sd in sorted(P[name])]
            x, reps, sd_ = bt.X(name, c)
            row[c] = dict(E=float(np.mean(E)), E_sd=float(np.std(E, ddof=1)) if len(E) > 1 else None, X=x,
                          X_sd=None if np.isnan(sd_) else float(sd_), X_ci=ci(reps), p90=float(np.mean(p90)))
        if "val" in P[name][sorted(P[name])[0]]:
            row["val"] = float(np.mean([np.median(P[name][sd]["val"]) for sd in sorted(P[name])]))
        tab[name] = row
    out["table"] = tab
    out["floor"] = {c: float(np.median(floor[c])) for c in CONDS}
    out["gauge"] = {c: dict(ok=float(np.mean(ref[f"{c}|gauge_ok"])), median_dT=float(np.median(np.abs(ref[f"{c}|dT"]))))
                    for c in CONDS}
    if "O" in P:      # NC2 (E1d) / PC (E1): O's excess ratios along L and along F, against P1's 1.3 bound
        xo, ro, _ = bt.X("O", "ID")
        nc = {}
        for c in SHIFT:
            x, r, _ = bt.X("O", c)
            nc[c] = dict(ratio=x / xo, ci=ci(r / ro))
        lmax = max(("L-", "L+"), key=lambda c: nc[c]["ratio"]); fmax = max(("F-", "F+"), key=lambda c: nc[c]["ratio"])
        stL = "PASS" if nc[lmax]["ci"][0] >= 1.3 else ("FAIL" if nc[lmax]["ci"][1] < 1.3 else "INC")
        stF = "PASS" if nc[fmax]["ci"][1] <= 1.3 else ("FAIL" if nc[fmax]["ci"][0] > 1.3 else "INC")
        out["O_ratios"] = dict(detail=nc, L_degrades=stL, F_flat=stF,
                               NC2=("PASS" if stL == stF == "PASS" else ("FAIL" if "FAIL" in (stL, stF) else "INC")))
    if PI not in P or not any(n.split("-")[0] in U_BASE for n in P):
        return out
    U = [n for n in P if n.split("-")[0] in U_BASE and (n.count("-") == 0 or n.split("-", 1)[1] in TTS)]
    Ustd = [n for n in U if "-" not in n]
    CAL = [n for n in P if n.split("-")[0] in CAL_SI and (n.count("-") == 0 or n.split("-", 1)[1] in TTS)]
    crit = {}
    xid, xid_r, _ = bt.X(PI, "ID")
    # P1 flatness
    p1 = {}
    for c in SHIFT:
        x, r, _ = bt.X(PI, c)
        p1[c] = dict(ratio=x / xid, ci=ci(r / xid_r), status=status_le(x / xid, r / xid_r, 1.3))
    crit["P1"] = dict(detail=p1, status=agg([v["status"] for v in p1.values()]))
    # P4 parity vs best U incl. TTS (all conditions) and vs O
    p4 = {}
    for c in CONDS:
        x, r, _ = bt.X(PI, c)
        bx, br, bn = bt.best(U, c)
        p4[c] = dict(ratio=x / bx, ci=ci(r / br), best=bn, status=status_le(x / bx, r / br, 1.1))
    p4b = {}
    if "O" in P:
        for c in CONDS:
            x, r, _ = bt.X(PI, c); xo, ro, _ = bt.X("O", c)
            p4b[c] = dict(diff=x - xo, ci=ci(r - ro), status=status_le(x - xo, r - ro, 0.13))
    crit["P4"] = dict(detail=p4, detail_O=p4b, status=agg([v["status"] for v in p4.values()] + [v["status"] for v in p4b.values()]))
    # P2 gap vs U incl. TTS at F+, L+; also vs U without TTS (v1 rule) for the record
    p2, p2v1 = {}, {}
    for c in ("F+", "L+"):
        x, r, _ = bt.X(PI, c)
        bx, br, bn = bt.best(U, c)
        p2[c] = dict(ratio=x / bx, ci=ci(r / br), best=bn, status=status_le(x / bx, r / br, 0.7))
        bx, br, bn = bt.best(Ustd, c)
        p2v1[c] = dict(ratio=x / bx, ci=ci(r / br), best=bn)
    crit["P2"] = dict(detail=p2, v1_rule_without_TTS=p2v1, status=agg([v["status"] for v in p2.values()]))
    # P3 vs SI-unit calibrated at L-, L+
    p3 = {}
    if CAL:
        for c in ("L-", "L+"):
            x, r, _ = bt.X(PI, c)
            bx, br, bn = bt.best(CAL, c)
            p3[c] = dict(ratio=x / bx, ci=ci(r / br), best=bn, status=status_le(x / bx, r / br, 0.7))
        crit["P3"] = dict(detail=p3, status=agg([v["status"] for v in p3.values()]))
    # P3b parity with calibrated Froude B5
    if "B5" in P:
        p3b = {}
        for c in CONDS:
            x, r, _ = bt.X(PI, c); xb, rb, _ = bt.X("B5", c)
            p3b[c] = dict(ratio=x / xb, ci=ci(r / rb), status=status_le(x / xb, r / rb, 1.1))
        crit["P3b"] = dict(detail=p3b, status=agg([v["status"] for v in p3b.values()]))
    # K2 (per seed, point estimates)
    k2 = False
    for sd in sorted(P[PI]):
        xi = np.median(P[PI][sd]["ID"] - floor["ID"])
        for c in SHIFT:
            if np.median(P[PI][sd][c] - floor[c]) > 2 * xi + 0.1:
                k2 = True
    crit["K2"] = k2
    # model gate
    if "B4" in P:
        crit["model_gate"] = dict(E_ID=tab[PI]["ID"]["E"], ratio_B4=xid / bt.X("B4", "ID")[0],
                                  status=bool(tab[PI]["ID"]["E"] <= 0.6 and xid / bt.X("B4", "ID")[0] <= 1.25))
    # excess-definition robustness (S-7): linear (median E - median floor), quadrature, raw E; P1 worst ratio and P4b worst
    rob = {}
    for nm, fn in (("paired", None), ("linear", lambda e, f: np.median(e) - np.median(f)),
                   ("quadrature", lambda e, f: np.sqrt(max(np.median(e) ** 2 - np.median(f) ** 2, 0))),
                   ("raw", lambda e, f: np.median(e))):
        if fn is None:
            X = {c: bt.X(PI, c)[0] for c in CONDS}
        else:
            X = {c: float(np.mean([fn(P[PI][sd][c], floor[c]) for sd in sorted(P[PI])])) for c in CONDS}
        rob[nm] = dict(P1_worst=max(X[c] / X["ID"] for c in SHIFT),
                       P1_worst_cond=max(SHIFT, key=lambda c: X[c] / X["ID"]))
    out["excess_definitions"] = rob
    # tails (S-8): p90 ratio and flagged fraction
    out["tails"] = {c: dict(p90_pi=tab[PI][c]["p90"], p90_ratio_ID=tab[PI][c]["p90"] / tab[PI]["ID"]["p90"],
                            flagged=1 - out["gauge"][c]["ok"]) for c in CONDS}
    out["criteria"] = crit
    return out


def agg(sts):
    return "FAIL" if "FAIL" in sts else ("INC" if "INC" in sts else "PASS")


def fmt(out):
    L = []
    L.append(f"scene {out['scene']} T {out['T']} ckpt {out['ckpt']} test {out['test']}")
    L.append("floor (R-sim median E): " + " ".join(f"{c}:{out['floor'][c]:.3f}" for c in CONDS))
    L.append("method".ljust(16) + "".join(c.rjust(15) for c in CONDS) + "   val   seeds")
    for name, row in sorted(out["table"].items()):
        cells = []
        for c in CONDS:
            if c in row:
                sd = row[c]["X_sd"]
                cells.append(f"{row[c]['E']:.3f}/{row[c]['X']:.3f}" + (f"+-{sd:.2f}" if sd is not None else ""))
            else:
                cells.append("-")
        L.append(name.ljust(16) + "".join(x.rjust(15) for x in cells) + f"  {row.get('val', float('nan')):.3f}  {len(out['seeds'][name])}")
    L.append("cells: median E / paired excess X +- seed sd of X (radii)")
    if "criteria" in out:
        L.append(json.dumps(out["criteria"], indent=1))
        L.append("excess definitions: " + json.dumps(out["excess_definitions"]))
        L.append("tails: " + json.dumps(out["tails"]))
    return "\n".join(L)


if __name__ == "__main__":
    scene = sys.argv[1] if len(sys.argv) > 1 else "grav"
    T = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
    ck = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
    test = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "-" else None
    PI = sys.argv[5] if len(sys.argv) > 5 else "pi"        # piV1: criteria for pi-WM's best case (v1 seed-0 weights)
    out = analyze(scene, T, ck, test, PI)
    out["pi_model"] = PI
    tag = f"{scene}_T{T}_c{ck}" + (f"@{test}" if test else "") + ("" if PI == "pi" else f"_{PI}")
    json.dump(out, open(os.path.join(RES2, f"analysis_{tag}.json"), "w"), indent=1)
    s = fmt(out)
    open(os.path.join(RES2, f"tables_{tag}.txt"), "w").write(s)
    print(s)
