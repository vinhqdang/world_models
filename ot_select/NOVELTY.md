# Is "what does the foreign pool lack?" a new question? (2027-01-02)

Question: two unlabelled clip sets differ by source (camera, country) and by proportions of situations. Which situations of the target are missing from the pool?
Five searches (alphaXiv, web); nine papers read through targeted questions on the PDF, the rest seen as abstracts only. "Not found" below means not found in these searches.

| part of the question | already done by |
|---|---|
| rare or absent class, under domain and label shift | 2612.46109 (29 Dec 2026): frozen vision-language model judges existence by confidence, not counts; needs class names. In their setting the target lacks classes of the source, the mirror of ours |
| class present in one domain only, found by transport mass | 2605.05567: masked transport, score on transported mass, theory; needs source labels |
| when it is impossible | 2512.01152 (TMLR): without assumptions on the shift nothing beats chance; sufficient: new class separable and known classes of the target inside the support of the source. Also 2207.13048 (abstract) for label shift only |
| global mean mixes shift with content | 2611.16257: compares means over matched stimuli, exact error formulas |
| camera directions in frozen V-JEPA features | 2612.26682: few directions, removed with a few people filmed by every camera (a balanced design) |
| label-free removal of source | 2611.19350: works when clusters align with the source; correlation between source and content is listed as not studied |
| novelty scores on driving clips measure the dataset | 2608.01336: frozen V-JEPA 2, source AUC 1.00, chance inside one dataset |
| what differs between driving sets | 2609.03677: text description of the difference, Boston against Singapore; accuracy falls sharply for rare differences |

**Verdict: not new as a problem or as a method.** Every component exists, two of them in December 2026.

Not found: these parts put together for driving video, with few target labels, a pool whose source is almost perfectly separable, and truth known by construction.
The published guarantee does not cover that case: it asks the target's known classes to lie inside the support of the source, and here a probe separates the sources (AUC 0.965).
Strongest objection to using this gap: a vision-language model asked "is there a clip with X" in both sets avoids the shared feature space altogether, and is the
first baseline a reviewer will name. The gap is an application study, not a method paper.

Possible data: DENSEWORLD-115k (2608.01049), 115,687 clips of 22 Indian cities, released as a list of sources and a rebuild script, not videos; no manoeuvre labels seen.

## Small test: centring on a few matched day clips (`PLAN_anchor.md`, `anchor.py`, `anchor.txt`)
In turn + refusal, 200 draws. Night units refused (percent):

| pool | own mean | 5 day clips each | 20 day clips each | wanted |
|---|---|---|---|---|
| 30 clips, 15 night | 43.0 | 34.0 | 29.3 [27.4, 31.2] | low |
| all clips, 94 night | 8.7 | 22.5 | 14.2 | low |
| all clips, no night | 79.8 | 73.0 | 82.3 | high |

**Not repaired** by the rule set before (at most 20 in the first row). It helps when the pool's mix is distorted and costs a little when it is not.
Part of the remaining refusals in the crowded pool is scarcity (12 night units for 15 night clips), not a wrong offset; the two were not separated.
