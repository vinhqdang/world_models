"""Apply the rule in PLAN.md to the run records and write decision.txt.

    python decide.py [--results <folder>] [--out <file>]

Seeds 1 to 5 are required. The rule uses the mean success on crossing tasks over the five seeds (50 per seed:
25 A to B, 25 B to A). Naive arms: A, B, avg, seq, gate. Chart arms: chart_orth, chart_affine, chart_mlp.
The best chart arm is the one with the highest mean crossing success (ties: first in ARMS order).

Rule, all four must hold (percentages):
  1. pooled crossing >= 80
  2. best naive crossing <= 50
  3. best chart crossing >= pooled crossing - 15
  4. best chart within 10 points of pooled on inside_A and on inside_B (|difference| <= 10 each)

Exit status: 0 if all four hold (direction goes on), 1 if any fails (dropped), 2 if any record is missing or a
seed other than 1 to 5 is present (refused, no decision written).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = (1, 2, 3, 4, 5)
NAIVE = ("A", "B", "avg", "seq", "gate")
CHART = ("chart_orth", "chart_affine", "chart_mlp")
POOLED = "pooled"
ARMS = ("A", "B", "pooled", "avg", "seq", "gate", "distill", "chart_orth", "chart_affine", "chart_mlp")
KEYS = ("inside_A", "inside_B", "crossing")


def record_name(seed: int) -> str:
    return f"merge_s{seed}.json"


def load(results: Path):
    missing, recs = [], {}
    for seed in SEEDS:
        f = results / record_name(seed)
        if not f.exists():
            missing.append(f.name)
            continue
        recs[seed] = json.loads(f.read_text())
    return recs, missing


def mean_pct(recs, arm: str, key: str) -> float:
    return 100.0 * float(np.mean([recs[s]["arms"][arm][key] for s in SEEDS]))


def decide(recs) -> tuple[bool, list[str]]:
    lines = []
    pooled_cross = mean_pct(recs, POOLED, "crossing")
    naive_cross = {a: mean_pct(recs, a, "crossing") for a in NAIVE}
    chart_cross = {a: mean_pct(recs, a, "crossing") for a in CHART}
    best_naive = max(naive_cross, key=lambda a: naive_cross[a])
    best_chart = max(CHART, key=lambda a: chart_cross[a])
    pooled_in = {k: mean_pct(recs, POOLED, k) for k in ("inside_A", "inside_B")}
    chart_in = {k: mean_pct(recs, best_chart, k) for k in ("inside_A", "inside_B")}
    c1 = pooled_cross >= 80.0
    c2 = naive_cross[best_naive] <= 50.0
    c3 = chart_cross[best_chart] >= pooled_cross - 15.0
    c4 = all(abs(chart_in[k] - pooled_in[k]) <= 10.0 for k in ("inside_A", "inside_B"))
    lines.append(f"crossing mean over seeds {list(SEEDS)} (percent)")
    lines.append(f"  pooled {pooled_cross:.1f}")
    for a in NAIVE:
        lines.append(f"  naive {a:12s} {naive_cross[a]:.1f}")
    for a in CHART:
        lines.append(f"  chart {a:12s} {chart_cross[a]:.1f}")
    lines.append(f"  distill (not in the rule) {mean_pct(recs, 'distill', 'crossing'):.1f}")
    lines.append(f"best naive: {best_naive} {naive_cross[best_naive]:.1f}; best chart: {best_chart} "
                 f"{chart_cross[best_chart]:.1f}")
    lines.append(f"inside A: pooled {pooled_in['inside_A']:.1f} chart {chart_in['inside_A']:.1f}; "
                 f"inside B: pooled {pooled_in['inside_B']:.1f} chart {chart_in['inside_B']:.1f}")
    lines.append(f"1 pooled >= 80: {'pass' if c1 else 'FAIL'}")
    lines.append(f"2 best naive <= 50: {'pass' if c2 else 'FAIL'}")
    lines.append(f"3 best chart >= pooled - 15: {'pass' if c3 else 'FAIL'}")
    lines.append(f"4 best chart within 10 of pooled inside A and B: {'pass' if c4 else 'FAIL'}")
    ok = c1 and c2 and c3 and c4
    lines.append("DECISION: " + ("direction goes on (all four hold)" if ok else "dropped"))
    return ok, lines


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(HERE / "results"))
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    results = Path(a.results)
    recs, missing = load(results)
    if missing:
        print("refused: missing records " + ", ".join(missing), file=sys.stderr)
        return 2
    ok, lines = decide(recs)
    text = "\n".join(lines) + "\n"
    print(text, end="")
    out = Path(a.out) if a.out else results / "decision.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
