# REVIEW_r12: final check after commit 7805cdb (main.tex 3 lines, online_resource_1.tex 3 lines)

## Recommendation: ACCEPT (minor wording nits only; one pre-submission to-do that is not a review issue)

Every number in the changed text was recomputed from `strengthen/out_fast/bench_fastsdp.json` and `strengthen/out_fast_fullrank/bench_fastsdp.partial.json` and matches. No substantive issue is open. The wording suggestions below are optional.

## r11 items

| Item | Status | Note |
|---|---|---|
| N1 sweep "conic faster at 1 and 10 pairs" | RESOLVED | The claim is deleted. The new text says the sweep has one problem, one replicate and no failure count, that the conic total equals the set-up at one pair (so that pair failed; 0.1184 = 0.1184 s in the data), and that conic totals are not comparable where pairs failed. Fig. S2 caption says the same. The 114 / 144 / 5 191 s figures are correct. |
| N2 band label | RESOLVED | Now "129 of 906 with a margin from 10^-6 to 10^-3". Data: tiny 219/280, small 129/906, clear 56/942. |
| N3 cap range | RESOLVED | "14 to 18 % (main) and 1 to 3 % (full-rank)": main clear 18.3 % exact, 14.4 % estimated; full-rank clear 1.3 % and 3.0 %. The 71 to 73 % for the small band is also reproduced (71.4, 73.2). |
| N4 side-by-side sentence | RESOLVED (nit) | "cells finished before the first interruption (up to d=16, q=4) were timed while the other design was running" is true by construction. It is less specific than the docstring, which gives main up to d=16 q=4 lin unknown and full-rank up to d=16 q=4 poly known. Optional: add "(main design: linear basis, unknown noise; full-rank design: polynomial basis, known noise)". |
| N5 wording (intro "some larger problems"; p0 = 1 sentence) | RESOLVED | "for some larger problems whose fibre has a clear interior" fits 12/26 and 40/43. The comma before "and" in the list sentence remains and is harmless. |
| N6 gap definition | RESOLVED | "its certificate minus its upper end, divided by one plus the absolute generic upper end" matches `summarise()`: `(fc - fhi)/(1 + abs(ghi))`, with `fhi` as fallback when `ghi` is absent (not the case in the estimated-moment cells reported). Values: main clear 0.146 (0.15), full clear 0.120 (0.12), main small 0.249 (0.25). |
| N7 "12 of 26" denominator | RESOLVED | "12 of the 26 main-design cells with n̄ ≤ 64" is correct (26 clear cells with 24 ≤ n̄ ≤ 64, 12 with speed-up > 1); 40 of 43 in the full-rank design also verified. |
| 3 (benchmark design sentence) | RESOLVED (grammar nit) | Now names the exact-moment variant, d = 32, n̄ = 96 and the post hoc full-rank design, and points to S5. The sentence has three "and"s in a row ("extended to ... and with an exact-moment variant, and a post hoc full-rank design (...) and compares"). Optional fix: "uses the synthetic design of the scalability claims, extended to d=32 and n̄=96 and with an exact-moment variant, plus a post hoc full-rank design (Online Resource 1, Section S5). It compares the time per pair of ...". |
| 8 (p0 = 1, tiny band) | RESOLVED | "Two of the eight cells with p0=1 (main design, exact moments) had a margin below 10^-6 ... speed-ups 9.8 and 10.9." Data: the two cells have margins 2.7e-8 and 5.8e-8 and speed-ups 10.88 and 9.84. Eight p0 = 1 cells in total (4 main, 4 full-rank). The range 9.8 to 12.0 in main is also correct (9.84 to 12.00). |
| 11 (sweep) | RESOLVED | See N1; "one problem and one replicate" is now stated. |
| 12 (speed-up column) | RESOLVED | Acceptable. Each speed-up is median generic / median path, so the reader can recompute any cell from Table S2 (checked: 0.00875/0.000804 = 10.88). Optional clause: "(generic time divided by path time)", to fix the direction. Counts such as 12 of 26 need a manual pass over the table, which is tolerable for a supplementary table. |

## Checks of the new text against the data

- p0 = 1, tiny margin: both cells are main design, exact moments, and have p0 = 1, margins 2.7e-8 and 5.8e-8. ✓.
- Iteration cap (mf_iters ≥ 20 000, one or both ends): main clear 18.3 % / 14.4 %, full-rank clear 1.3 % / 3.0 %. ✓. "At both ends" in the main text is unchanged and not re-verified here.
- Gap definition and values ✓ (above).
- Sweep sentence ✓ (data at 1 pair: fibre total = set-up). The sentence "the conic totals are therefore not comparable with the generic ones where conic pairs failed" is correctly hedged. The quoted 144 s at 1 000 pairs may also contain failures, which the sentence permits.
- Failure counts 404/2 128 (219+129+56), 119/1 980 (all of them with unknown noise per r11, 116 with n̄ ≥ 24), generic 25/2 128 and 0/1 980 ✓.

## Grammar and compile logs

- The changed sentences read correctly; the only nits are listed above.
- `main.log` and `online_resource_1.log`: no `Overfull`, no undefined references or citations, no `!` errors. Only hyperref bookmark-level and PDF-string warnings (harmless). Both PDFs are newer than or equal to the .tex files (04:13).

## Skim of main.pdf (substantive points only)

1. **Open red TODO in the PDF (Statements and Declarations, Code availability): "[TODO: add the archived release DOI (e.g. Zenodo) after the verdict]".** The TODO is a known pending author action (it was already open in r6). It must be replaced by the DOI before submission, because a red TODO and a data statement without a persistent identifier would draw an editorial return. Fix: archive the release on Zenodo, put "doi:10.5281/zenodo.XXXXXXX" in the sentence, delete `\todo{...}` (main.tex L737) and the header comment at L11.
2. Nothing else found. The abstract is 234 words, under the Springer limit of 250. The abstract states the failed gates and negative results plainly. The funding, competing-interests, ethics, data, code, author-contribution, ORCID and generative-AI statements are present (the ORCID in the PDF text is only a line-break artefact; the .tex is correct). I raise no new methodological point beyond r8 to r11.
