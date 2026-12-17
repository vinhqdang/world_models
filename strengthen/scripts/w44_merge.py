"""Final aggregation (PREREG_v4_4.md section 8): runner summaries -> summary.json -> decide_v4_4 -> verdict.json.

usage: python3 -I w44_merge.py [--root42 strengthen/out_v42] [--root44 strengthen/out_v44] [--proof strengthen/PROOF_REVIEW.md]
Reads <root44>/T0.json, <root42>/summary_{w1,g2f,sim}.json, <root44>/summary_{w1pop,w3x,kncov,tru,scale}.json and the proof
review verdict (decide_v4_4.parse_proof_review). Calls decide_v4_4.validate_summary first (fails loudly on any missing key),
then decide; writes <root44>/summary.json and <root44>/verdict.json. Writes nothing else.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decide_v4_4 as DEC  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root42", default="/home/user/world_models/strengthen/out_v42")
    ap.add_argument("--root44", default="/home/user/world_models/strengthen/out_v44")
    ap.add_argument("--proof", default="/home/user/world_models/strengthen/PROOF_REVIEW.md")
    a = ap.parse_args()
    R2, R4 = a.root42, a.root44
    t0 = json.load(open(f"{R4}/T0.json"))
    w1 = json.load(open(f"{R2}/summary_w1.json"))["summary"]
    w1.update(json.load(open(f"{R4}/summary_w1pop.json"))["summary"])          # v4.4 population check (signed, independent truth)
    kn = json.load(open(f"{R4}/summary_kncov.json"))
    tru = json.load(open(f"{R4}/summary_tru.json"))
    s = dict(software_tests_pass=bool(t0["pass"]),
             proof_review=dict(verdict=DEC.parse_proof_review(open(a.proof).read()), fixes_applied=DEC.PROOF_FIXES_APPLIED),
             w1=w1,
             g2f={k: v for k, v in json.load(open(f"{R2}/summary_g2f.json")).items() if k in ("pair1", "pair2")},
             sim=json.load(open(f"{R2}/summary_sim.json"))["summary"],
             w3=json.load(open(f"{R4}/summary_w3x.json"))["summary"],
             kncov={k: kn[k] for k in ("pair1", "pair2")},
             tru={k: tru[k] for k in ("pair1", "pair2")},
             scale=json.load(open(f"{R4}/summary_scale.json")))
    DEC.validate_summary(s)
    json.dump(s, open(f"{R4}/summary.json", "w"), indent=1, default=float)
    c = DEC.criteria(s)
    label, claims, excl, venue = DEC.decide(c)
    json.dump(dict(criteria=c, decision=label, venue=venue, tru_adopted=DEC.TRU_ADOPTED, kncov_adopted=DEC.KNCOV_ADOPTED,
                   claims=claims, not_claimed=excl), open(f"{R4}/verdict.json", "w"), indent=1, default=float)
    print("verdict written:", f"{R4}/verdict.json")


if __name__ == "__main__":
    main()
