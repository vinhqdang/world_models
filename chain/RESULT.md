# Dropped on development worlds, 2027-01-01

Test seeds 1 to 5 were not run. Error over 30 steps relative to the normal model, seeds 901 / 902:

| arm | wind, stick | gain, stick | dead zone, stick | gain, wind |
|---|---|---|---|---|
| adding predictions | 0.080 / 0.074 | 0.062 / 0.058 | 0.062 / 0.055 | 0.048 / 0.046 |
| chain, the idea | 0.105 / 0.091 | 0.055 / 0.057 | 0.065 / 0.064 | 0.097 / 0.098 |
| trained on joint data | 0.071 / 0.077 | 0.033 / 0.034 | 0.055 / 0.064 | 0.028 / 0.034 |
| adding weights | 0.535 / 195 | 0.361 / 0.420 | 0.478 / 6e11 | 0.242 / 0.249 |

The rule asks for half the error of the best other arm. `scan.py` shows why this cannot be repaired by better networks:
with perfect single-change models, adding predictions is off by only 3 to 10 percent for friction limits 0.5 to 3.0.
Changes interact strongly only near rest, which is a small part of a trajectory here.
Side result: adding predictions is far better than adding weights, which sometimes diverges.
