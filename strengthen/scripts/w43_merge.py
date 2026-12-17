"""Final aggregation (PREREG_v4_3.md section 8): v4.2 runner summaries + v4.3 additions -> summary.json -> decide_v4_3 ->
verdict.json.

usage: python3 -I w43_merge.py [--root42 strengthen/out_v42] [--root43 strengthen/out_v43]
Reads <root43>/T0.json, <root42>/summary_{w1,g2f,sim,w3}.json, <root43>/summary_w3nt.json, <root43>/summary_kncov.json.
Calls decide_v4_3.validate_summary first (fails loudly on any missing key), then decide; writes <root43>/summary.json and
<root43>/verdict.json. Writes nothing else.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decide_v4_3 as DEC  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root42", default="/home/user/world_models/strengthen/out_v42")
    ap.add_argument("--root43", default="/home/user/world_models/strengthen/out_v43")
    a = ap.parse_args()
    R2, R3 = a.root42, a.root43
    t0 = json.load(open(f"{R3}/T0.json"))
    w3 = json.load(open(f"{R2}/summary_w3.json"))["summary"]
    nt = json.load(open(f"{R3}/summary_w3nt.json"))
    w3["bet_per_cell_nt"], w3["bet_pooled_nt"] = nt["bet_per_cell_nt"], nt["bet_pooled_nt"]
    kn = json.load(open(f"{R3}/summary_kncov.json"))
    s = dict(software_tests_pass=bool(t0["pass"]),
             w1=json.load(open(f"{R2}/summary_w1.json"))["summary"],
             g2f={k: v for k, v in json.load(open(f"{R2}/summary_g2f.json")).items() if k in ("pair1", "pair2")},
             sim=json.load(open(f"{R2}/summary_sim.json"))["summary"],
             w3=w3, kncov={k: kn[k] for k in ("pair1", "pair2")})
    DEC.validate_summary(s)
    json.dump(s, open(f"{R3}/summary.json", "w"), indent=1, default=float)
    c = DEC.criteria(s)
    label, claims, excl, venue = DEC.decide(c)
    json.dump(dict(criteria=c, decision=label, venue=venue, kncov_adopted=DEC.KNCOV_ADOPTED, claims=claims, not_claimed=excl),
              open(f"{R3}/verdict.json", "w"), indent=1, default=float)
    print("verdict written:", f"{R3}/verdict.json")


if __name__ == "__main__":
    main()
