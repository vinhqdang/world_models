"""G2 kill-test decision function (DESIGN_G2.md v2, Section 8.5; review B-3). Total over every input vector, mechanical,
no redraws. The evaluation script produces the input vector; this file maps it to exactly one outcome and its claim.

Inputs (all required):
  gates     bool   Step 0: G1-G6 and the Step-0c noise gate all pass
  controls  bool   Step 1: PC, NC1, SC behave (a failure is a pipeline fault)
  model     bool   Step 2: model gate
  K2        bool   pi-WM excess > 2 X_ID + 0.1 at a gated E1 condition (either seed, point estimate)
  K3        bool   P5'(i) Spearman < 0.4 (point estimate)
  P1, P4, P2, P3, P3b, P5, P6, NC2, V, R   each one of 'PASS', 'FAIL', 'INC'
    P1  flatness of pi-WM across the six shifted E1 conditions
    P4  parity: pi-WM not worse than the best uncalibrated baseline incl. test-time striding (TTS), and than O + margin
    P2  gap at F+ and L+ against U (incl. TTS)
    P3  gap at L- and L+ against SI-unit calibrated models (B3, B3p, B4, incl. TTS)
    P3b equivalence with calibrated Froude B5 at all conditions
    P5  SOD on test-camera clips ranks the zoo beyond ID error (P5'(i) and (ii))
    P6  E2 (rendered MuJoCo) replication of P1 and P4
    NC2 attribution control on E1d (oracle-gauge O degrades along L, not along F)
    V   Step 0b pixel gauge head gate
    R   robustness: P4 holds at 3x tracker noise
A criterion supports a claim only when it is 'PASS' (its 90% interval is on the right side of the threshold); 'INC'
(interval straddles) and 'FAIL' both withhold the claim and are reported as such. There is no second draw.

Outcome = (headline, claim modifiers). The headline is decided by a fixed precedence:
  INVALID       gates or controls fail          -> fix the pipeline and rerun every step; no scientific claim
  INCONCLUSIVE  model gate fails                -> no claim; G2 shelved unless re-pre-registered (no redraw)
  KILL          K2, or (no method level and no metric level)
  M3 / M2 / M1  method level (see below), with '+SOD' if the metric level is reached
  METRIC        no method level, metric level reached
Method level: M3 = P1, P4, P2, P3 pass; M2 = P1, P4, P3 pass (P2 not); M1 = P1, P4 pass (P3 not); none otherwise.
Metric level: reached iff P5 = PASS and not K3.
"""
from itertools import product

STAT = ("PASS", "FAIL", "INC")
CRIT = ("P1", "P4", "P2", "P3", "P3b", "P5", "P6", "NC2", "V", "R")
BOOL = ("gates", "controls", "model", "K2", "K3")

CLAIMS = {
    "M3": "pi-WM extrapolates across zoom, frame rate and physical size where augmentation, test-time striding, gauge "
          "conditioning and SI-unit calibration do not, without calibration.",
    "M2": "pi-WM matches the best uncalibrated baseline including test-time striding at every shift without calibration, "
          "range selection or resampling logic, and beats SI-unit calibrated models along physical size.",
    "M1": "pi-WM is a calibration-free normalisation that is at parity with the best uncalibrated baseline including "
          "test-time striding; no extrapolation advantage is claimed.",
    "METRIC": "Symmetry analysis (two-parameter gauge, gauge-error law, Froude-consistent simulation) and SOD on test-camera "
              "clips as a label-free diagnostic that ranks world models beyond in-distribution error; no method claim.",
    "KILL": "G2 is killed: no method claim and no metric claim survive.",
    "INVALID": "Pipeline fault: fix and rerun every step (gates, controls, models, criteria) on the same pre-registration.",
    "INCONCLUSIVE": "Model gate failed: no claim; G2 is shelved unless re-pre-registered.",
}


def method_level(c):
    if c["P1"] == "PASS" and c["P4"] == "PASS":
        if c["P3"] == "PASS":
            return "M3" if c["P2"] == "PASS" else "M2"
        return "M1"
    return None


def decide(v):
    """v: dict with every key of BOOL (bool) and CRIT (status). Returns dict(headline, claim, modifiers)."""
    for k in BOOL:
        if not isinstance(v[k], bool):
            raise TypeError(k)
    for k in CRIT:
        if v[k] not in STAT:
            raise ValueError(k)
    if not (v["gates"] and v["controls"]):
        return dict(headline="INVALID", claim=CLAIMS["INVALID"], modifiers=[])
    if not v["model"]:
        return dict(headline="INCONCLUSIVE", claim=CLAIMS["INCONCLUSIVE"], modifiers=[])
    ml = method_level(v)
    metric = v["P5"] == "PASS" and not v["K3"]
    if v["K2"] or (ml is None and not metric):
        return dict(headline="KILL", claim=CLAIMS["KILL"], modifiers=[])
    head = ml if ml else "METRIC"
    claim = CLAIMS[head]
    mods = []
    if ml and metric:
        head += "+SOD"
        claim += " SOD on test-camera clips ranks world models beyond in-distribution error."
    if ml and not metric:
        mods.append("SOD reported as a diagnostic only (P5 not passed)" + ("; no metric claim (K3)" if v["K3"] else ""))
    if ml:
        mods.append("calibrated Froude B5: parity claimed" if v["P3b"] == "PASS"
                    else "calibrated Froude B5: parity not established (reported)")
        mods.append("attributed to similarity (NC2 pass)" if v["NC2"] == "PASS"
                    else "not attributed to similarity: drag control did not behave (NC2 " + v["NC2"] + ")")
        mods.append("holds at 3x tracker noise" if v["R"] == "PASS" else "claim restricted to the measured tracker noise")
    mods.append("replicated on rendered MuJoCo tracks (E2)" if v["P6"] == "PASS"
                else "E2 does not replicate: claims restricted to E1")
    mods.append("pixel gate passes (visual claim: learned localisation + classical physical fit)" if v["V"] == "PASS"
                else "pixel-level gauge head fails: visual claim restricted to classical tracking")
    return dict(headline=head, claim=claim, modifiers=mods)


def all_vectors():
    for bs in product((False, True), repeat=len(BOOL)):
        for cs in product(STAT, repeat=len(CRIT)):
            yield {**dict(zip(BOOL, bs)), **dict(zip(CRIT, cs))}
