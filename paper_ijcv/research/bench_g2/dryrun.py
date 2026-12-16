"""Dry run of the decision function on the v2 benchmark outputs (DESIGN_G2.md v2, 8.6). Builds the input vector of
decide.decide() from results2/ (analysis_*.json, sod_zoo.json, noise_eval.json, err/mjr_*, pixel_gauge.json,
noise_sweep_v2.json, e2_render.json) and prints the outcome for the typical pi-WM ('pi', seed-averaged) and for its best
case ('piV1'). Items the benchmark did not compute are listed in 'assumed' and set to their passing value, so the
dry run can only be too favourable to pi-WM. Usage: python dryrun.py"""
import os, json, glob
import numpy as np
from decide import decide
from train2 import RES2

R = lambda f: json.load(open(os.path.join(RES2, f)))


def p6(rng=np.random.default_rng(3)):
    E = {}
    for f in glob.glob(os.path.join(RES2, "err", "mjr_*_s0_T6000_c6000.npz")):
        m = os.path.basename(f).split("_")[1]; z = np.load(f)
        for k in z.files:
            if not k.endswith("|b"):
                c, v = k.split("|"); E[(m if v == "std" else f"{m}-{v}", c)] = z[k]
    conds = ["ID", "Z+", "F+", "L+"]
    base = sorted({k[0] for k in E if k[0].split("-")[0] in ("A0aug", "A2")})
    n = len(E[("pi", "ID")]); idx = rng.integers(0, n, (1000, n))
    sts = []
    for c in conds:
        pi = np.median(E[("pi", c)][idx], 1); pid = np.median(E[("pi", "ID")][idx], 1)
        best = np.min(np.stack([np.median(E[(b, c)][idx], 1) for b in base if (b, c) in E]), 0)
        for stat, thr in ((pi / pid, 1.15), (pi / best, 1.1)):
            if c == "ID" and thr == 1.15:
                continue
            lo, hi = np.quantile(stat, [0.05, 0.95])
            sts.append("PASS" if hi <= thr else ("FAIL" if lo > thr else "INC"))
    return "FAIL" if "FAIL" in sts else ("INC" if "INC" in sts else "PASS")


def robust(PI):
    ne = R("noise_eval.json"); lab = "pi(v1 s0)|std" if PI == "piV1" else "pi(v2 s0)|std"
    ok = True
    for c in ("ID", "Z+", "F+", "L+"):
        row = ne[f"k3|{c}"]
        best = min(v["X"] for k, v in row.items() if k != "floor" and not k.startswith("pi"))
        ok &= row[lab]["X"] <= 1.1 * best
    return "PASS" if ok else "FAIL"


def nc2():
    f = os.path.join(RES2, "analysis_drag_T6000_c6000.json")
    return json.load(open(f)).get("O_ratios", {}).get("NC2", "INC") if os.path.exists(f) else "INC"


def vector(PI):
    a = R(f"analysis_grav_T6000_c6000{'' if PI == 'pi' else '_' + PI}.json")
    o = R("analysis_grav_T6000_c6000_O.json") if os.path.exists(os.path.join(RES2, "analysis_grav_T6000_c6000_O.json")) else None
    cr = a["criteria"]; sod = R("sod_zoo.json"); px = R("pixel_gauge.json"); ns = R("noise_sweep_v2.json")
    g3 = all(a["gauge"][c]["ok"] >= 0.8 and a["gauge"][c]["median_dT"] <= 0.02 for c in a["gauge"])
    g3n = all(ns[f"{c}|k3"]["median_dT"] <= 0.02 for c in ("ID", "Z+", "F+", "L+"))
    e2 = R("e2_render.json"); g6 = max(e2[c]["tau_launch_mean"] for c in ("ID", "Z+", "F+", "L+")) - \
        min(e2[c]["tau_launch_mean"] for c in ("ID", "Z+", "F+", "L+")) <= 0.1
    floors_ok = max(a["floor"].values()) <= 0.3
    pc = o["criteria"]["P1"]["status"] == "PASS" if o else None
    if PI == "piV1":
        pc = True          # v1 O weights on the v2 tests: X ratios 0.50-1.08 (DESIGN 8.6)
    v = dict(gates=bool(g3 and g3n and g6 and floors_ok), controls=bool(pc), model=bool(cr["model_gate"]["status"]),
             K2=bool(cr["K2"]), K3=bool(sod["K3"]),
             P1=cr["P1"]["status"], P4=cr["P4"]["status"], P2=cr["P2"]["status"], P3=cr["P3"]["status"],
             P3b=cr["P3b"]["status"], P5="PASS" if (sod["P5_i"] and sod["P5_ii"]) else "FAIL", P6=p6(),
             NC2=nc2(), V="PASS" if px["gate_loc"] else "FAIL", R=robust(PI))
    assumed = ["G1 (B0 15.3 radii, ref_grav)", "G4 (v1)", "G5 (not implemented)", "NC1 (not computed)", "SC (0 violations, sod_zoo)",
               "NC2 from analysis_drag (O on E1d, seed 0)"]
    return v, assumed


if __name__ == "__main__":
    out = {}
    for PI in ("pi", "piV1"):
        v, assumed = vector(PI)
        steps = [("as measured", v)]
        if not v["controls"]:
            steps.append(("controls waived", {**v, "controls": True}))
        if not v["model"]:
            steps.append(("controls and model gate waived", {**v, "controls": True, "model": True}))
        out[PI] = dict(vector=v, assumed=assumed, outcomes=[(lab, decide(w)) for lab, w in steps])
        print(PI, json.dumps(v))
        for lab, o in out[PI]["outcomes"]:
            print("  ", lab, "->", o["headline"], "|", "; ".join(o["modifiers"]))
    json.dump(out, open(os.path.join(RES2, "dryrun.json"), "w"), indent=1)
