# REVIEW_r11: verification round after the r10 revision (main.tex 35 pp., online_resource_1.tex 18 pp.)

Scope: the diff of commit ac9113d (main.tex, online_resource_1.tex, `analyse_fastsdp.py`, `fast_table.tex`), the r10 items, the new OR1 "Per-cell results" paragraph, the rewritten main-text paragraph "Fibre paths (exploratory)", the introduction sentence, the p0 = 1 paragraph, and the memory and side-by-side sentences in OR1 S5 and S6. Every number was recomputed from `out_fast/bench_fastsdp.json` and `out_fast_fullrank/bench_fastsdp.partial.json` with my own script (cells and pairs re-derived from the reps; Slater band from the minimum `slater_margin` over the reps). Nothing was edited or committed.

## Recommendation: MINOR

Ten of the twelve r10 items are resolved or mostly so, and the numbers in the new paragraphs are reproduced, with three exceptions in the OR1 paragraph (items N1, N2, N3 below). The one that matters is N1: the sweep statement "the conic path was faster than the generic programs at 1 and 10 pairs" rests on totals that exclude pairs on which the conic solve failed (the stored 1-pair conic total equals the set-up time to every digit). The other two are a mislabelled band and an ambiguous range. All are one-sentence fixes. There is no MAJOR issue.

## r10 items

| # | Status | Reason |
|---|---|---|
| 1 | RESOLVED | Every pointer in main.tex now matches `online_resource_1.aux`: Tables S5 and S6 (L588, dm_control and synthetic), Figure S3 with Tables S9 and S10 (L628, S12), Table S7 (L707, KNCOV), Fig. S2 and Table S2 (L577), Fig. S1 in S4 (L552); sections S1, S2 (L509, L535), S4, S5 (L574), S5 and S6 (L577), S6 (L394, 451, 457, 717), S9 (L638, 641), S10 (L539, 543), S11 (L537), S12 (L628) all point at the content meant. |
| 2 | RESOLVED | Intro (L127) now says the halving of the variables reduced solve time only for a line null space, small problems and, matrix-free, large problems with a clear interior. Matches the data (see N5 for a wording nit). |
| 3 | PARTLY | L574 now points to Section S5 (correct). "the same synthetic design extended to ..." is unchanged; the exact-moment variant and full-rank design are additions. |
| 4 | RESOLVED | OR1 S5 discloses the side-by-side running and now says finished cells were kept and only unfinished cells run. Matches the docstring (see N4 for the cell range). |
| 5 | RESOLVED | OR1 S6 now says the 14 GB kill on an n̄=64 cell estimated at 0.7 GB shows the estimate covers set-up arrays only. Verified: `setup_mem_est` of the full-rank d=32, q=2, lin, unknown, exact cell is 729 916 032 B (0.73 GB); the known-noise cells 0.57 GB; docstring says about 14 GB resident. The S6 sentence "stops at n̄=96 because its cells must fit a 4 GiB budget" is unchanged but now reads as a set-up budget. |
| 6 | RESOLVED | The mixed range "0.12 to 0.25" is gone from main. OR1 gives 0.15 / 0.12 (clear, main / full rank) and 0.25 (main, small band) for the conic path, which I reproduce. The quantity is still not defined by a formula (N6). |
| 7 | RESOLVED | "mostly stopped at its limit" is removed from main; OR1 gives 71 to 73 % and 45 to 59 % for the small band (verified). |
| 8 | PARTLY | (a) "0.2 %" replaced by "all but one of 1 495 pairs" (verified). (c) the S0 ≻ 0 sentence is reordered correctly. (b) not addressed: two of the eight p0 = 1 cells (the main-design exact-moment cells, 10.88 and 9.84) have a Slater band "tiny", where the closed form's own condition S0 ≻ 0 is numerically not met; neither paragraph says so. |
| 9 | RESOLVED | The main paragraph is 352 words (was 510), keeps design, speed-ups, failures, set-up, and moves gaps, brackets, sweep, run record to OR1. |
| 10 | RESOLVED | Main defines the speed-up median as taken over the cells in which the path solved a pair; OR1 states "11 of 16 cells" (verified). |
| 11 | PARTLY | The sweep sentence moved to OR1 and now states "generic, without its set-up" and "fibre totals with the set-up". "One problem, one replicate" is not stated, and the 1 and 10 pair comparison is unreliable (N1). |
| 12 | PARTLY | "sample" replaced by "estimated" in all 105 estimated rows (no "sample" left). No speed-up column was added; the 12/26 and 40/43 counts still cannot be read from the table. |

## New issues

**N1. MINOR. OR1 S6 sweep: "the conic path was faster than the generic programs at 1 and 10 pairs" is not supported.** In `time_pairs` a failed conic pair is recorded as an error and its time is not added, and the sweep stores `fibre = sum(T["fibre"]) + set-up`. At 1 pair the stored conic total is 0.1184148200000017 s and the stored set-up is 0.1184148200000017 s, i.e. the sum of conic pair times is exactly zero, so the single conic pair failed and the total is set-up only. At 10 pairs the total 0.543 s minus set-up 0.111 s is 0.43 s, 0.043 s per pair against about 0.14 s per pair at 40 to 1 000 pairs (7.03 s, 25.9 s, 144.1 s), so most or all of those pairs probably also failed (failures of the sweep were not stored, so this is an inference). Replace "the conic path was faster than the generic programs at 1 and 10 pairs and slower from 40 pairs at n̄=16" by "the conic path was slower than the generic programs from 40 pairs at n̄=16 (7.0 against 4.8 s at 40 pairs; the totals at 1 and 10 pairs exclude conic pairs that failed and are not comparable)", or rerun the sweep with failures counted. The 1 000-pair totals (114, 144, 5 191 s) are unaffected as totals but their conic figure also excludes any failed pairs; add "one known-noise problem, estimated moments".

**N2. MINOR. OR1 S6: "129 of 906 with a margin below 10^-3" mislabels the band.** The 906 pairs are the small band only (margin from 10^-6 to below 10^-3); pairs below 10^-3 including the tiny band are 348 failures of 1 186. Replace by "129 of 906 with a margin from 10^-6 to 10^-3".

**N3. NIT. OR1 S6: the range "in 1 to 18 %" for a clear margin.** It follows "of the pairs of the main design" but spans both designs. Values (one or both ends at the cap): main design 18.3 % (exact moments) and 14.4 % (estimated); full-rank design 1.3 % and 3.0 %; both ends 2.4 %, 1.5 %, 0.1 %, 0.6 %. Write "in 14 to 18 % of the pairs of the main design and 1 to 3 % of the full-rank design with a clear margin (at one or both ends)".

**N4. NIT. OR1 S5 side-by-side sentence.** "their cells up to d=16, q=4 were timed while the other design ran on another core" differs slightly from the docstring of `bench_fastsdp.py`: the main design ran side by side up to d=16, q=4, lin, unknown noise (the poly cells of that size ran alone), the full-rank design up to d=16, q=4, poly, known noise. The docstring does not say "another core". Write "the cells of the main design up to d=16, q=4, linear basis, unknown noise, and of the full-rank design up to d=16, q=4, polynomial basis, known noise, were timed while the other design was running".

**N5. NIT. Intro (L127) and p0 = 1 paragraph (L455), wording.** (i) Intro: "for larger problems whose fibre has a clear interior" holds for the full-rank design (40 of 43 cells) but in the main design only 12 of 26 such cells were faster; "in a matrix-free form, often for larger problems..." is safer. Grammar is otherwise fine ("it halves the variables, and in an exploratory benchmark it reduced solve time only when ..., for small problems, and, in a matrix-free form, for larger problems ..." is a correct but long list; consider "only when the null space is a line, for small problems and, ...", dropping the comma before "and"). (ii) L455: grammar and logic are now fine. Add "(two of the eight cells have a Slater margin below 10^-6)" after "9.8 to 12.0 times faster" (item 8b).

**N6. NIT. Definition of "relative gap".** OR1 says "median relative gap of the conic path" without defining it. The `gap` field is (certificate minus fibre upper end) over (1 + |generic upper end|); add this in one clause.

**N7. NIT. Main L577: "12 of 26 main-design cells" has an unstated denominator.** The 26 are the clear-margin cells with n̄ from 24 to 64 (24: 5, 32: 7, 48: 6, 64: 8); there are 33 clear cells with n̄ ≥ 24 in the main design, but the 7 at n̄=96 have no generic reference and no speed-up. Add "with n̄ from 24 to 64".

Compile state (item 4 of the task): `main.log` and `online_resource_1.log` have no errors, no undefined references or citations, no "??" in either PDF text and no Overfull box (the only "Error" string in main.log is the bibliography title "Error bounds" in a Sturm reference); OR1 has three Underfull hbox notices (badness 1 990 to 10 000, source lines 71, 93-94, 97-98; harmless). Page counts: main.pdf 35, online_resource_1.pdf 18. The PDFs are newer than the .tex files. The `analyse_fastsdp.py` change is the single "sample" to "estimated" label.

## Numbers verified

Cells, pairs, failures
- Main design: 112 cells, 2 128 pairs. Conic fibre failures 404; by band tiny 219 of 280 (14 cells), small 129 of 906 (46 cells), clear 56 of 942 (52 cells). Generic failures 25 (all in the tiny band), matrix-free 0.
- Full-rank design: 99 cells, 1 980 pairs (small 2 cells, 40 pairs; clear 97 cells, 1 940 pairs). Conic failures 119, all with unknown noise (known 0); 116 with n̄ ≥ 24. Generic failures 0.
- 11 of 16 cells at n̄=64 have a conic speed-up in the main design (median 0.131); full rank has 11 cells at n̄=64 (median 0.168, five of sixteen not run: the last stored cell is d=32, q=2, lin, unknown, exact).

Iteration cap (`mf_iters`, sum over the two interval ends, 40 000 maximum; pairs solved by all paths)
- Main, small band: exact 71.4 % at least 20 000 (44.7 % at 40 000); estimated 73.2 % (59.0 %). OR1 "71 to 73 %, both ends 45 to 59 %" correct.
- Main, clear band: 18.3 % (exact), 14.4 % (estimated) at least 20 000; both ends 2.4 %, 1.5 %. Full rank, clear: 1.3 %, 3.0 %; both ends 0.1 %, 0.6 %. Overall "1 to 18 %" holds only for one-or-both ends across designs (N3).
- Tiny band (main): 14 of 60 at least 20 000 (not in the text).

Brackets
- Exact moments, clear band, `mf_gap_hi` > 1e-3: main 1 of 553, full rank 0 of 942; pooled 1 of 1 495. Correct.

Relative gap of the conic path (`gap` field, estimated moments)
- Main, clear: 0.146 (0.15); main, small: 0.249 (0.25); full rank, clear: 0.120 (0.12). Correct.

Speed-ups and set-up
- p0 = 1 (n̄=4, known noise): main 10.88, 12.00, 9.84, 11.07 (bands tiny, clear, tiny, small); full rank 10.61, 11.14, 11.70, 11.87 (all clear). Range 9.84 to 12.00 correct.
- Conic median by n̄: main 4: 5.76; 6: 1.61; 8: 1.45; 12: 0.69; 16: 0.67; 24: 0.50; 32: 0.52; 48: 0.50; 64: 0.131. Full rank: 6.10; 1.68; 1.55; 1.18; 1.03; 0.58; 0.74; 0.55; 0.168. "about 1.6 at 6", "below one from 12 (main) and from 24 (full rank)", "0.13 and 0.17 at 64" correct.
- Matrix-free faster in 0 of 60 main cells and 0 of 2 full-rank cells with margin below 10^-3 ("never faster" correct). Clear band, n̄ 24 to 64: main 12 of 26 faster (n̄=64: 8 of 8, 1.03 to 4.79); full rank 40 of 43 (n̄=64 median 9.16, maximum 20.88). Correct.
- Fibre set-up median: n̄=64 23.7 s (main), 22.5 s (full rank); n̄=96 194.7 s. Correct.

Sweep (main design, n̄=16, known noise, estimated moments; totals in s): generic 0.19 / 1.08 / 4.77 / 19.5 / 114.03; conic 0.12 / 0.54 / 7.03 / 25.9 / 144.11 (see N1); matrix-free 5.40 / 52.9 / 212 / 835 / 5 191. The 114, 144, 5 191 figures are correct.

Memory (OR1 S6): `setup_mem_est` 729 916 032 B for the full-rank d=32, q=2, lin, unknown cell; the process was killed at about 14 GB resident (docstring). Correct; the estimated-moments kill cell has the same design and estimate.
