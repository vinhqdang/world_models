# Can partial transport decline a target that has no match? Plan, written before any run (2027-01-02)

Fact used. Target uniform on n clips, chosen set uniform on k = c n clips. In units of 1/k each target holds c units and each chosen clip 1, so the
transport problem has integral optimal plans, and minimising over the chosen set as well is a minimum-cost assignment of c n units to distinct clips.
It is solved exactly (no greedy step). Partial transport with a price tau per unit left unmatched is the same assignment with refusal columns of cost tau.
In an optimal plan no accepted pair costs more than tau. If no two targets want the same clip, the optimum is: each target takes its c nearest, refuse if beyond tau.
Prediction: partial transport equals "in turn, refuse if beyond tau" when the pool is large, and can differ only when targets compete for clips.

Test. Target 6 night + 6 day Vietnamese clips, c = 2, k = 24. Pool: Nexar events with all night clips (94), 5, or none; size full, or cut to 30 (crowded).
tau: 90th percentile of the distance to the 2nd nearest pool clip over 40 other Vietnamese day clips (the pool's own day coverage). 200 draws. Encoder feature, raw and centred
(means from the pool as given). Rivals with the same tau: in turn + refusal; pooled nearest. Exact balanced transport for reference.

Reported: share of night units refused (want high when the pool has no night, low when it has all), share of day units refused (want about 10 percent),
night units accepted with a day clip (junk), mean cost of accepted pairs.
Rules (interval = 95 percent over draws; draws share clips, so it is optimistic):
 A. Refusal works at all: with no night in the pool, night units refused >= 50 percent and at least 30 points above day units.
 B. Partial transport earns its place: total penalised cost aside, its accepted units of the right kind exceed those of in turn + refusal by >= 5 points
    (of 24 units) in some pool, interval above 0. If B fails, transport is an exact solver for a simple rule, not a better method.
