"""Summarise the exploratory fibre-solver benchmark (not pre-registered).

Reads bench_fastsdp.json (or the .partial.json) from the main design and the supplementary full-rank design and
writes fast_summary.json plus a LaTeX per-cell table for Online Resource 1.  Cells are grouped by the smallest
certified Slater margin over replicates: "tiny" (< 1e-6, a numerically absent interior), "small" (< 1e-3) and
"clear" (>= 1e-3).  Speed-ups are per-pair median times of the
generic program divided by those of the fibre path; set-up time of the fibre path is reported next to them.
"""
import argparse
import json
import os

import numpy as np


def load(path):
    for name in ("bench_fastsdp.json", "bench_fastsdp.partial.json"):
        p = os.path.join(path, name)
        if os.path.exists(p):
            with open(p) as fh:
                return json.load(fh), name
    raise SystemExit(f"no benchmark output in {path}")


BANDS = ("tiny", "small", "clear")


def band(m):
    return "tiny" if m < 1e-6 else ("small" if m < 1e-3 else "clear")


def cell_rows(data, design):
    rows = []
    for c in data["cells"]:
        if "skipped" in c:
            rows.append(dict(design=design, d=c["d"], q=c["q"], n=c["n"], basis=c["basis"], noise=c["noise"],
                             skipped=c["skipped"]))
            continue
        reps = c["reps"]
        fails = {k: sum(r.get(k + "_failures", 0) for r in reps) for k in ("generic", "fibre", "mf")}
        pairs = sum(r.get("n_pairs", 0) for r in reps)
        rows.append(dict(
            design=design, d=c["d"], q=c["q"], n=c["n"], basis=c["basis"], noise=c["noise"], exact=c["exact"],
            p0=reps[0]["p0"], full_dim=reps[0]["full_dim"],
            slater=band(min(r["slater_margin"] or 0 for r in reps)),
            slater_margin=float(min(r["slater_margin"] or 0 for r in reps)),
            pairs=pairs, fails=fails,
            t_generic=c["median_generic"], t_fibre=c["median_fibre"], t_mf=c["median_mf"],
            setup_fibre=float(np.median([r["t_setup_fibre"] for r in reps])),
            speedup_fibre=c.get("speedup_fibre"), speedup_mf=c.get("speedup_mf"),
            cert_valid=all(r.get("cert_valid", True) for r in reps),
            mf_cert_valid=all(r.get("mf_cert_valid", True) for r in reps)))
    return rows


def group(rows, key):
    out = {}
    for name, sel in [("all", lambda r: True)] + [(b, lambda r, b=b: r["slater"] == b) for b in BANDS]:
        rs = [r for r in rows if "skipped" not in r and sel(r) and r.get(key)]
        if not rs:
            continue
        s = np.array([r[key] for r in rs])
        out[name] = dict(cells=len(rs), median=float(np.median(s)), min=float(s.min()), max=float(s.max()),
                         faster=int((s > 1).sum()))
    return out


def fmt(x, nd=2):
    return "--" if x is None else (f"{x:.{nd}g}" if x < 100 else f"{x:.0f}")


HEADER = (r"design & basis/noise & $\bar n$ & $p_0$ & mom. & Slater & generic (s) & fibre (s) & mf (s) & "
          r"fibre set-up (s) & fails g/f/m \\")


def latex(rows):
    lines = [r"\begin{longtable}{llrrlrrrrrr}",
             r"\caption{Exploratory fibre-solver benchmark by cell (not pre-registered; the full-rank design is post hoc).}"
             r"\label{tab:fast}\\",
             r"\toprule",
             HEADER,
             r"\midrule",
             r"\endfirsthead",
             r"\multicolumn{11}{l}{\textit{Table \thetable\ continued}}\\",
             r"\toprule",
             HEADER,
             r"\midrule",
             r"\endhead"]
    for r in rows:
        if "skipped" in r:
            continue
        lines.append(" & ".join([
            "main" if r["design"] == "main" else "full rank", f"{r['basis']}/{r['noise']}", str(r["n"]),
            str(r["p0"]), "exact" if r["exact"] else "estimated", r["slater"],
            fmt(r["t_generic"]), fmt(r["t_fibre"]), fmt(r["t_mf"]), fmt(r["setup_fibre"]),
            "/".join(str(r["fails"][k]) for k in ("generic", "fibre", "mf"))]) + r" \\")
    lines += [r"\bottomrule", r"\end{longtable}"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="strengthen/out_fast")
    ap.add_argument("--full-rank", default="strengthen/out_fast_fullrank")
    ap.add_argument("--out", default="strengthen/out_fast")
    a = ap.parse_args()
    dm, nm = load(a.main)
    df, nf = load(a.full_rank)
    rows = cell_rows(dm, "main") + cell_rows(df, "full_rank")
    summ = dict(sources=dict(main=nm, full_rank=nf), exploratory=True, protocol="not pre-registered")
    for design in ("main", "full_rank"):
        rs = [r for r in rows if r["design"] == design]
        live = [r for r in rs if "skipped" not in r]
        summ[design] = dict(
            cells=len(live), skipped=len(rs) - len(live),
            pairs=sum(r["pairs"] for r in live),
            failures={k: sum(r["fails"][k] for r in live) for k in ("generic", "fibre", "mf")},
            fibre_failures_by_slater={b: [sum(r["fails"]["fibre"] for r in live if r["slater"] == b),
                                          sum(r["pairs"] for r in live if r["slater"] == b)] for b in BANDS},
            cells_by_slater={b: sum(1 for r in live if r["slater"] == b) for b in BANDS},
            speedup_fibre=group(rs, "speedup_fibre"), speedup_mf=group(rs, "speedup_mf"),
            p0_one=[dict(n=r["n"], basis=r["basis"], noise=r["noise"], exact=r["exact"],
                         speedup_fibre=r["speedup_fibre"]) for r in live if r["p0"] == 1],
            certs_valid=all(r["cert_valid"] and r["mf_cert_valid"] for r in live))
    if "sweep" in dm:
        summ["sweep"] = dm["sweep"]
    with open(os.path.join(a.out, "fast_summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1, default=float)
    with open(os.path.join(a.out, "fast_table.tex"), "w") as fh:
        fh.write(latex(rows))
    print(json.dumps({k: v for k, v in summ.items() if k != "sweep"}, indent=1, default=float))


if __name__ == "__main__":
    main()
