"""Exhaustive test of decide.py (review B-3): every one of 2^5 x 3^10 = 1,889,568 input vectors maps to exactly one
headline with a non-empty claim, and the mapping is monotone (turning any FAIL/INC into PASS, or clearing a kill flag,
never gives a lower headline). Run: python test_decide.py"""
from decide import decide, all_vectors, BOOL, CRIT, CLAIMS

RANK = {"INVALID": -2, "INCONCLUSIVE": -1, "KILL": 0, "METRIC": 1, "M1": 2, "M1+SOD": 3, "M2": 4, "M2+SOD": 5,
        "M3": 6, "M3+SOD": 7}


def test_total_and_monotone():
    seen = {}
    n = 0
    for v in all_vectors():
        o = decide(v)
        assert o["headline"] in RANK, o
        assert o["claim"], o
        seen[o["headline"]] = seen.get(o["headline"], 0) + 1
        n += 1
        if not (v["gates"] and v["controls"] and v["model"]):
            continue
        r = RANK[o["headline"]]
        for k in CRIT:                     # improving one criterion never lowers the headline
            if v[k] != "PASS":
                w = dict(v); w[k] = "PASS"
                assert RANK[decide(w)["headline"]] >= r, (v, k)
        for k in ("K2", "K3"):             # clearing a kill flag never lowers the headline
            if v[k]:
                w = dict(v); w[k] = False
                assert RANK[decide(w)["headline"]] >= r, (v, k)
    assert n == 2 ** len(BOOL) * 3 ** len(CRIT)
    assert set(seen) == set(RANK), seen      # every outcome is reachable
    return n, seen


def test_examples():
    base = {**{k: True for k in ("gates", "controls", "model")}, "K2": False, "K3": False, **{k: "PASS" for k in CRIT}}
    assert decide(base)["headline"] == "M3+SOD"
    assert decide({**base, "P2": "FAIL"})["headline"] == "M2+SOD"
    assert decide({**base, "P2": "FAIL", "P3": "INC"})["headline"] == "M1+SOD"
    assert decide({**base, "P4": "FAIL"})["headline"] == "METRIC"
    assert decide({**base, "P4": "FAIL", "P5": "INC"})["headline"] == "KILL"
    assert decide({**base, "K2": True})["headline"] == "KILL"
    assert decide({**base, "K3": True})["headline"] == "M3"
    assert decide({**base, "controls": False})["headline"] == "INVALID"
    assert decide({**base, "model": False})["headline"] == "INCONCLUSIVE"


if __name__ == "__main__":
    test_examples()
    n, seen = test_total_and_monotone()
    print(f"OK: {n} vectors, each mapped to exactly one outcome; monotone; counts {seen}")
