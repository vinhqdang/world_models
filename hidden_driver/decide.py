"""Apply the rule in PLAN.md to the run records and write results/decision.txt.

    python decide.py [--results <folder>] [--out <file>]

Medians are over the 15 worlds of each shape (seeds 201..205 x strengths 0.5, 1, 1.5). The primary score is err_in
(steady_30, light_15, no_push). err_out (push_80, push_100) is reported but not used in the rule.

Rule, per shape; all four must hold in both shapes:
  1. base median err_in >= 1.0
  2. wind_all median err_in <= 0.35
  3. ssm_joint median err_in <= 0.5 * min(long, jepa, latent7, lin26, ssm_exo) medians
  4. min(rnd_mix, rnd_ft, rnd_only) medians >= 0.5 and >= 1.5 * ssm_joint median

Exit status: 0 if the direction holds, 1 if it is dropped, 2 if any record is missing (no decision is written).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SHAPES = ("linear", "stiction")
STRENGTHS = (0.5, 1.0, 1.5)
SEEDS = (201, 202, 203, 204, 205)
ARMS = ("base", "long", "jepa", "latent7", "lin26", "ssm_exo", "ssm_joint", "ssm_crude",
        "wind_hist", "wind_all", "rnd_mix", "rnd_ft", "rnd_only")
PRIMARY = "err_in"
SIMPLE_FIXES = ("long", "jepa", "latent7", "lin26", "ssm_exo")
RANDOM_ARMS = ("rnd_mix", "rnd_ft", "rnd_only")


def record_name(shape: str, strength: float, seed: int, arm: str) -> str:
    return f"{shape}_s{strength}_{seed}_{arm}.json"


def load(results: Path):
    """Return (records, missing). records[(shape, strength, seed, arm)] = dict with err_in and err_out."""
    recs, missing = {}, []
    for shape in SHAPES:
        for strength in STRENGTHS:
            for seed in SEEDS:
                for arm in ARMS:
                    f = results / record_name(shape, strength, seed, arm)
                    if not f.exists():
                        missing.append(f.name)
                        continue
                    rec = json.loads(f.read_text())
                    recs[(shape, strength, seed, arm)] = rec
    return recs, missing


def median(recs, shape, arm, key=PRIMARY, strength=None):
    vals = [r[key] for (s, st, _, a), r in recs.items()
            if s == shape and a == arm and (strength is None or st == strength)]
    return float(np.median(vals)) if vals else float("nan")


def evaluate(recs):
    """Per-shape criteria. Returns (lines, all_hold, failed) where failed lists (shape, criterion) pairs."""
    lines, failed = [], []
    for shape in SHAPES:
        m = {arm: median(recs, shape, arm) for arm in ARMS}
        best_simple = min(m[a] for a in SIMPLE_FIXES)
        best_rnd = min(m[a] for a in RANDOM_ARMS)
        c1 = m["base"] >= 1.0
        c2 = m["wind_all"] <= 0.35
        c3 = m["ssm_joint"] <= 0.5 * best_simple
        c4 = best_rnd >= 0.5 and best_rnd >= 1.5 * m["ssm_joint"]
        lines.append(f"[{shape}]")
        lines.append(f"  1. failure present:      base median err_in {m['base']:.3f} >= 1.0            "
                     f"{'PASS' if c1 else 'FAIL'}")
        lines.append(f"  2. hidden driver causes: wind_all median err_in {m['wind_all']:.3f} <= 0.35        "
                     f"{'PASS' if c2 else 'FAIL'}")
        lines.append(f"  3. log holds, simple fixes miss: ssm_joint {m['ssm_joint']:.3f} <= 0.5 x best simple fix "
                     f"{best_simple:.3f} (= {0.5 * best_simple:.3f})  {'PASS' if c3 else 'FAIL'}")
        lines.append(f"  4. little data not enough: best rnd {best_rnd:.3f} >= 0.5 and >= 1.5 x ssm_joint "
                     f"({1.5 * m['ssm_joint']:.3f})  {'PASS' if c4 else 'FAIL'}")
        for name, ok in (("1", c1), ("2", c2), ("3", c3), ("4", c4)):
            if not ok:
                failed.append((shape, name))
    return lines, not failed, failed


def table(recs):
    lines = ["Medians over 15 worlds per shape (err_in = primary, err_out = push_80/push_100, not in the rule)",
             f"{'arm':<10}" + "".join(f"{s + ' err_in':>16}{s + ' err_out':>18}" for s in SHAPES)]
    for arm in ARMS:
        row = f"{arm:<10}"
        for shape in SHAPES:
            row += f"{median(recs, shape, arm):>16.3f}{median(recs, shape, arm, 'err_out'):>18.3f}"
        lines.append(row)
    lines.append("")
    lines.append("Medians of err_in by strength (5 seeds each)")
    for shape in SHAPES:
        lines.append(f"[{shape}]  " + "  ".join(f"s={st}" for st in STRENGTHS))
        for arm in ARMS:
            lines.append(f"  {arm:<10}" + "".join(f"{median(recs, shape, arm, strength=st):>12.3f}"
                                                     for st in STRENGTHS))
    return lines


def decide(results: Path, out: Path | None = None) -> int:
    recs, missing = load(results)
    if missing:
        print(f"refusing to decide: {len(missing)} of {len(SHAPES) * len(STRENGTHS) * len(SEEDS) * len(ARMS)} "
              f"records missing, e.g. {missing[:3]}", file=sys.stderr)
        return 2
    crit, holds, failed = evaluate(recs)
    if holds:
        verdict = "VERDICT: the direction holds in both shapes. Next step: a method that does not need the known equations."
    else:
        why = "; ".join(f"{s} criterion {c}" for s, c in failed)
        verdict = f"VERDICT: the direction is dropped. Failed: {why}."
    text = "\n".join(crit + [""] + table(recs) + ["", verdict]) + "\n"
    print(text, end="")
    target = out if out is not None else results / "decision.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    return 0 if holds else 1


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(HERE / "results"))
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    return decide(Path(a.results), Path(a.out) if a.out else None)


if __name__ == "__main__":
    sys.exit(main())
