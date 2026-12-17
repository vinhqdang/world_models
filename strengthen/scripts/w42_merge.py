"""Final aggregation (PREREG_v4_2.md section 8): summaries -> summary.json -> decide_v4_2 -> verdict.json.
usage: python3 -I w42_merge.py [--root strengthen/out_v42]
Reads <root>/T0.json (written by step 1: {"pass": bool, "log": ...}), summary_w1.json, summary_g2f.json, summary_sim.json,
summary_w3.json. Calls decide_v4_2.validate_summary first (fails loudly on any missing key), then decide, and writes
<root>/summary.json and <root>/verdict.json. Writes nothing else.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decide_v4_2 as DEC  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/user/world_models/strengthen/out_v42")
    a = ap.parse_args()
    R = a.root
    t0 = json.load(open(f"{R}/T0.json"))
    s = dict(software_tests_pass=bool(t0["pass"]),
             w1=json.load(open(f"{R}/summary_w1.json"))["summary"],
             g2f={k: v for k, v in json.load(open(f"{R}/summary_g2f.json")).items() if k in ("pair1", "pair2")},
             sim=json.load(open(f"{R}/summary_sim.json"))["summary"],
             w3=json.load(open(f"{R}/summary_w3.json"))["summary"])
    DEC.validate_summary(s)
    json.dump(s, open(f"{R}/summary.json", "w"), indent=1, default=float)
    c = DEC.criteria(s)
    label, claims, excl, venue = DEC.decide(c)
    json.dump(dict(criteria=c, decision=label, venue=venue, claims=claims, not_claimed=excl), open(f"{R}/verdict.json", "w"),
              indent=1, default=float)
    print("verdict written:", f"{R}/verdict.json")


if __name__ == "__main__":
    main()
