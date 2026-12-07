# Second-round referee report

Manuscript: "Counterfactual prediction under shared disturbances: when does structured transport beat residual reuse?" (`paper_cf/main.tex`, `sections/*.tex`, `main.pdf` of 2026-11-29 03:26, 56 pages). Target journal: International Journal of Approximate Reasoning.

Checked against: `REVIEW_round1.md` (round 1), `REVIEW_response.md`, `results/paper/R1–R6.md/.json`, `R5_synth.json`, `raw/*.json` (per-parent losses, recomputed independently), `results/cwk/STAGE0.md`, `tables/stats.json`, `make_artifacts.py`, `cwk/pipeline.py`, `cwk/kernels.py`, `main.log`, and the PDF text and rendered pages.

## Recommendation: minor revision, then submit

The revision is substantial and mostly accurate.
- All ten BLOCKING findings are addressed. Eight are fully fixed. Two have small leftovers: the abstract's registration wording (B5) and a nugget-dimension slip in the HH description (B10).
- The theorems now hold as stated. I found no new mathematical error that affects a result, only four small precision issues.
- I checked 70 numbers, including every entry of the new tail table, against the raw files. All match.

Five things still need fixing before submission:
1. A LaTeX cross-reference bug prints "Appendix Appendix X" 16 times in the PDF.
2. The Section 6.4 list of upstream cells where EB loses to HH is incomplete, and it understates how often EB loses on additive cells.
3. Two sentences overclaim on P1 (intro and discussion).
4. One sentence overclaims on the privileged rank (results).
5. Elsevier format limits: highlights over 85 characters, abstract of 321 words, and two tables overflowing the margin. IJAR-specific framing (partial identification) is missing.

None of these needs new experiments.

---

## 1. Status of round-1 BLOCKING and IMPORTANT findings

| ID | Status | Where (revised) | Comment |
|---|---|---|---|
| B1 | FIXED | `theory.tex:19`, `:25`; `appendix_proofs.tex:22`; `intro.tex:13` | States risk equality iff K=M ⇔ L*ϱ=ϱ a.s.; L*=I iff also M≻0; counterexample in text; proof correct. |
| B2 | FIXED | `theory.tex:43`, `:54`; `appendix_proofs.tex:40`; `main.tex:33` ("In general"); `intro.tex:14` | The d=r=1 pinning example is correct (det = −δb₁²). |
| B3 | FIXED (one omission, see N2) | `results.tex:40–56`, `tables/tab_tail.tex`, `main.tex:33`, `intro.tex:21`, `protocol.tex:30`, `discussion.tex:13,30`, `discussion.tex:36`, conclusion `:40` | All 14 table rows reproduced from raw (Section 3). "One failed fit/one poor seed" language is gone everywhere. hand_affine100 is added. The list of "other additive upstream cells" at `results.tex:54` omits hand_iid50 (EB worse in 5/5 seeds) and cup (4/5). |
| B4 | FIXED | `results.tex:9` | Values match `STAGE0.md` lines 10–64. |
| B5 | PARTIAL | `protocol.tex:16` correct; `intro.tex:18` correct ("before the new runs"); **`main.tex:33` still says "registered before the experiments"** | The abstract repeats the round-1 overstatement in milder form. |
| B6 | FIXED | `protocol.tex:22`, `results.tex:80`, `tab_verdicts`, `discussion.tex:26` | 63 pairs: 14 beneficial and 2 harmful violations. 42 pairs: 1 violation. Both recomputed from `R3.md`. |
| B7 | FIXED (new attribution issue, see N3) | `discussion.tex:26`; `theory.tex:83–84` (Remark labelled post hoc) | The deleted sentence is gone. The new P1 sentence attributes the failure only to the references, which is incomplete. |
| B8 | FIXED | `results.tex:3`, `:61` (83); `tab_gauge` caption ("sample standard deviation, n−1") | 82.6 (ddof 1) vs 67.4 (ddof 0) confirmed from `R5_synth.json`. "Over the three seeds" refers to the +J world only; say so. |
| B9 | FIXED | `results.tex:15` | 27.7 vs 97.5 confirmed. |
| B10 | PARTIAL (notation) | `setup.tex:33–35`, `protocol.tex:11`, `appendix_rest.tex:49–52`, `discussion.tex:34` | Ranks, bins, restarts and ridge 1e-6 match `pipeline.py:243,349,446,487` and `kernels.py:375`. The asymmetry is disclosed. **Leftover:** the HH transport is written with `nI_R` (`setup.tex:33`, `appendix_rest.tex:49`), but the HH lift has rank 4, not R. Write `nI_4` or "I of the lift rank". |
| I1 | FIXED | `theory.tex:44`, `:48` | |
| I2 | PARTIAL (one logic slip) | `theory.tex:77`; `appendix_proofs.tex:69` | "If ξ₁ is not symmetric, so that κ₃(ξ₁)≠0" is a non sequitur, because an asymmetric law can have κ₃=0. See T2. |
| I3 | FIXED | `theory.tex:21`, `:28` | |
| I4 | FIXED | `theory.tex:76`; `appendix_proofs.tex:67` | |
| I5 | FIXED in the theory (`theory.tex:25`) | | Leftover I_R in the estimator description (see B10). |
| I6 | FIXED | `setup.tex:27`; theory now uses "Bayes" throughout (no "EB" in `theory.tex`) | |
| I7 | FIXED (relabelled, not re-estimated) | `theory.tex:117,120`; `results.tex:21` | Acceptable. |
| I8 | FIXED | `theory.tex:81`; `related.tex:17`; `main.tex:33,39` | |
| I9 | FIXED | `intro.tex:13,15`; `theory.tex:68`; `related.tex:5` | "corrected headroom criterion" no longer appears. |
| I10 | FIXED per the author's documented check (`refs_verification.md:11`) | `theory.tex:60`, `discussion.tex:24` | Not independently re-verified. Wording nit: "(their equation 56, read in their appendix)" at `discussion.tex:24` reads oddly; drop "read in their appendix". |
| I11 | FIXED | `related.tex:7` ("its abstract states") | |
| I12 | PARTIAL (rerun not done; disclosed) | `results.tex:32`, `discussion.tex:36` | The overclaiming sentence is removed. The logic now rests on SB* vs quadrature on the same 64 parents (97.6 vs 92.0), which is valid. The 64-parent EB/HH ratio 0.451 (0.427 on 512) is confirmed. |
| I13 | FIXED | `results.tex:30` | Values confirmed (77.1/76.9, 75.8/75.9 vs 96.3/95.5). |
| I14 | FIXED | `theory.tex:102` | |
| I15 | FIXED | `protocol.tex:25–31` | |
| I16 | PARTIAL | title, abstract, `discussion.tex:18–20` | Reframing done. Project-log vocabulary remains in the main text: "Stage-2" (10× in sections, plus table captions), "earlier experiments/work" (6×), "kill test" (appendix). The IJAR fit is not argued (see N6). |
| I17 | FIXED for the main text | PDF pp. 19–26 | Main-text tables sit in their sections. Appendix tables follow the references inside the appendices, which is acceptable. **New:** two appendix tables overflow the margin (`main.log`: arms table 53.7 pt, theory-status table 42.1 pt; visible on PDF p. 44). |
| I18 | FIXED | `setup.tex:39`, `results.tex:26`, `tab_infolim` | 79/79/85/87 and 91/90/97/96 recomputed from `R2.json`. |
| I19 | PARTIAL | | Main text runs to p. 30 (31 with the highlights page), 56 pages in total. Acceptable for IJAR, but still long. |

---

## 2. Re-derivation of the revised theory

I re-derived every statement and proof in `sections/theory.tex` and `sections/appendix_proofs.tex`.

**Correct as stated:**
- Theorem 1:
  - eq. (risk) and eq. (excess), including the range argument range(Kᵀ) ⊆ range(M).
  - (i).
  - (ii): all three equivalences and the rank argument for L*=I.
  - (iv), including the g(a)=0 case.
  - The push-through identity with scalar nugget.
- Example 1: a(a−2a′)<0; the a=0 case gives equal risks a′²‖g‖².
- Example 2:
  - K=(1+aa′)I+(a′−a)J; excess 8(a′−a)²/(1+a²); symmetric completion 2(a′−a)²/(1+a²); reuse 2(a′−a)².
  - Eigenvalues 1±|α| with multiplicity 2, so the rank-≤3 set is {±J}.
  - **6−π ≈ 2.858 is correct** (E[1/(1+a²)]=π/4, E[(a′−a)²|a]=1/3+a²). My round-1 value π was wrong. Observed 2.83 (2.74–2.86, n=9) is confirmed from `R5_synth.json`.
- Proposition 1 (identification):
  - (a)–(d), including the sign bookkeeping of 𝒜(A).
  - (e): the range argument gives Γ_jk = c u_j u_kᵀ with |c|≤1, and S_jk determines c when u_j ∦ u_k.
- Proposition 2 (gauge): path construction via φ(x)=d(x,a)/(d(x,a)+d(x,a′)); transitivity of SO(r) for r≥2. The two-point average f²+C′−κ²/M+κ²ϱ²/M² has expectation ≥ C′. The worst case C′+2|L|κ+L²M > C′.
- Proposition 3 (sign): (a); (b) for both orderings, using M⁺MM⁺=M⁺; the C¹ argument via h(t)=s₁(z+t∇s₁(z)); the analytic argument; the flat-zero example.
- Remark 1.
- Theorem 2 (headroom): the Pythagoras identity and uniqueness; (a); (b) via Gᵀ(GGᵀ)⁺=G⁺; (c) Tweedie plus Cramér plus Cramér–Wold; the exchangeable examples (L*=1/2 and 0).
- Proposition 4 (decomposition): the cross term vanishes under the stated independence. "All four terms nonnegative, last two depend on L" is correct.

**Remaining precision issues (none affects a result):**
- **T1. Prop. 1(e) and Γ₀₀.** For j=0, Γ₀₀ is identified only when N is known (part (c)'s hypothesis). (e) is stated "under Assumption 1" without that hypothesis. Add: "(for j=0 or k=0, with N known as in (c))".
- **T2. Prop. 3(c), last sentence** (`theory.tex:77`). Replace "If ξ₁ is not symmetric, so that κ₃(ξ₁)≠0," with "If κ₃(ξ₁)≠0 (so that ξ₁ is not symmetric and the hypothesis above fails),". Also, the change is −2s₁(a)³κ₃v₁^{⊗3} (new minus old). Either write "differ by ±2s₁(a)³…" or fix the sign.
- **T3. Prop. 2 scope of the minimax claim** (`theory.tex:65`). "Among all measurable functions … minimax over this set" is proved only for d=1. Start the sentence with "In this case (d=1),". The abstract (`main.tex:33`) should also carry the hypotheses: "Without a basis and with Gaussian disturbances, the minimax rule for a scalar outcome ignores the factual outcome."
- **T4. Abstract, identification sentence** (`main.tex:33`). "Second moments identify the symmetric parts of the coefficient blocks" needs "when the products ψ_jψ_k are linearly independent" (or "generically"). The intro (`intro.tex:14`) has it right.

---

## 3. Numbers spot-checked (70; all match)

All values were recomputed from the stated source. The tail statistics were recomputed with my own script from `raw/*.json`, independent of `make_artifacts.py`.

**`tables/tab_tail.tex` (every cell of all 14 rows), from `raw/r2_*`, `raw/r3_*`:**
1–4. E1o P: ratio 0.41–0.45, median 0.34, top-5 share 5/3 %, trimmed 0.42.
5–8. E2o P: 0.44–0.47, 0.37, 8/3, 0.44.
9–12. E3o P: 0.21–0.25, 0.14, 10/4, 0.22.
13–16. SEALED: 0.26–0.28, 0.18, 7/3, 0.26.
17–20. E1o π=0.05: 0.19–0.20, 0.10, 10/5, 0.18. E3o π=0.05: 0.15–0.27, 0.12, 16/9, 0.19.
21–24. E1o r=d: 0.46–0.54, 0.31, 18/10, 0.46. E3o r=d: 0.35–0.48, 0.10, 27/8, 0.33.
25–29. E2o r=d: per-seed 4.22/4.43/3.73; median 0.29/0.24/0.19 (mean 0.24); top-5 88/90/90 (mean 89) vs HH 7; trimmed 0.49; parents 31, 66 and 490 among the five worst in 3/3 seeds.
30–34. fetch_iid50: per-seed 18.74/11.43/6.53/15.52/14.58; top-5 96/36/88/94/95 (mean 82) vs HH 12; median 0.78–0.98 (mean 0.87); trimmed 0.83/8.39/0.91/0.96/0.83 (mean 2.38); parents 57, 230 and 318 recur in 4/5.
35–38. hand_affine100: 1.27–6.21; top-5 42–82 (mean 60) vs HH 9; median 0.69–0.74 (0.71); trimmed 0.99.
39–41. cup_iid50: 1.37–1.64, 5/5, top-5 16/17. hand_load: 1.11–1.62, 5/5. fetch: 0.80–2.04, 3/5.
42. R² columns: 88.7/95.2, 90.2/95.5, 93.7/98.5, 95.6/98.8, 90.7/61.6, 99.8/97.7, 96.6/90.8, 97.8/96.7, 98.6/98.2 (`R2.json`, `R3.md`).

**Section on EB tail failure, abstract, intro, decision list:**
43. "factor of 18.7" (abstract) = max fetch_iid50 ratio.
44. hand_affine100 EB 90.8 [78.7, 96.2] vs HH 96.6 (`R3.md`).
45. fetch_iid50 EB 97.7 vs HH 99.8 (`R3.md`).
46. E2o r=d EB 61.6 [0.7, 95.5] and P3 entry −29.0 (61.64−90.65) (`R2.md:574`).
47. Decision list item 1: EB −2.21 on fetch_iid50 and −1.44 on cup_iid50 (`R3.md` differences table).
48. Decision list item 2: 19 and 94 (95.7−76.8, 96.6−2.6).
49. Abstract and intro: 4.8–6.5 (98.55−93.71, 95.49−90.24, 95.2−88.73), 3.2 (98.81−95.58), up to 10.6 (97.43−86.87).
50. Within-parent shares: RR 48/50/48/50, HH 79/79/85/87, EB 91/90/97/96 (`stats.json`, recomputed).
51. Pdata and iid50 values: 95.1/95.2, 95.2/95.3, 98.4/98.6 vs 89.0/89.0, 90.2/90.2, 93.9/94.0; 94.8/94.6/97.9 vs 88.6/89.4/93.2.
52. IFA 94.5/92.2/96.9/98.4; GLR 90.8/90.0/96.1/98.1; EB_NP 90.3/91.1/86.1/90.7; EB_flow 88.2/91.1/94.7/95.9.
53. SB* 97.7/97.9/99.7/99.7, gap 0.9–2.5; R2c 92.0/92.0 vs 97.6 (gap 5.6); first-64 ratio 0.45 vs 0.43.
54. K*_lm 0.3/33.9/−104.6/−549.6.
55. P2: +0.04/+0.02/+0.22; tanh 1.53/1.47/1.49.
56. P3: π-headroom 8.5–10.6 at π=0.05; at π=1, 0.97/0.85/0.99; r−d triples (3.7, 6.5, 3.5), (−29.0, 5.3, 3.3), (3.5, 4.8, 6.0).
57. P5: 63 pairs, 14 gains (18.6–20.6; 88.1–94.8), 2 harms (−2.21, −3.21); 42-pair reading, 1 violation; 5/9 cells within; HH ≤ 0.63; three EB-family arms −1.35 to −1.44; pure offsets ≤ 0.6.
58. Gauge: 80.4/43.2; 64.0/49.6/4.4; sd 82.6 (ddof 1); 9 fits at 99.8 and 9 at −38.8 to −44.0; −960.3; 98.8/98.6/98.5; 65.5 vs 65.7.
59. Replication: 49.1/98.3, 52.9/78.9, 52.4/−1.1; −14.2 vs −23.4; −100.9 vs −87.2 (`STAGE0.md`).
60. Stage-2: HH−RR 12.3 to 100.6 ("12 to 101"); −9.2/91.3; 0.5/99.1; 27.7/97.5; K*_lm 85.2 vs HH 91.3 (+6.11); Q* 98.5 vs 94.2; EB−HH ≤ 1.33 on 8 cells, 6.0 on the saturating cell; 2/9 without Q*.
61. Oracle R² ranges: 45–67 (new), 43–57 and 23–33 (Stage-2) (`R1.json`, `R2.json`).
62. Discussion: 12–34 for ρ 0.3–0.85 (12.3, 18.9, 24.5, 28.8, 29.6, 33.3, 33.8); 70–101 for ρ>1.4 (69.8, 94.0, 98.5, 100.6).
63. Sign: NLL 2.5493/1.2933; −4.1/96.3; 2.4334/2.1438; 54.1/92.3 (`R4.md:60–65`).
64. R6: 22.5→16.0; 93.5/94.8→80.9/82.8; reuse 52.2; K*_lm 94.6→50.2 [36.9, 62.4] (`R6.md`).

---

## 4. New issues

**N1. Broken appendix cross-references (layout, must fix).**
- The PDF prints "Appendix Appendix A/B/C/D/E/F" 16 times (e.g. PDF p. 3, "proved in Appendix Appendix A"; p. 8, "Appendix Appendix A gives the proofs"; p. 43, "(Appendix Appendix B)").
- It also prints "Section Appendix A.6" (proof of Theorem 1(iii)).
- Cause: elsarticle's `\appendix` makes `\ref{app:…}` expand to "Appendix X", and the source writes `Appendix~\ref{…}` and `Section~\ref{app:headroom}`.
- Fix: write `\ref{app:proofs}` without the preceding word, everywhere. Affected files: `intro.tex:11,25`, `setup.tex:35,39`, `theory.tex:3,100`, `protocol.tex:5,9,11`, `results.tex:3,9,11`, `appendix_rest.tex:54,59`, the `tab_rank1` caption, and `appendix_proofs.tex:24`. Alternatively, redefine the appendix label format.

**N2. The EB weakness on additive cells is understated, and the tail table selects cells** (`results.tex:54`, `tab_tail`, `discussion.tex:11`).
- I recomputed all nine upstream cells from raw.
- EB's mean loss exceeds HH's in the majority of seeds on **six of seven additive upstream cells**:

  | cell | EB/HH ratio | seeds worse |
  |---|---|---|
  | fetch_iid50 | | 5/5 |
  | cup_iid50 | 1.37–1.64 | 5/5 |
  | **hand_iid50** | **1.33–1.46** | **5/5** |
  | hand_load | 1.11–1.62 | 5/5 |
  | **cup** | **0.88–1.22** | **4/5** |
  | fetch | 0.80–2.04 | 3/5 |
  | hand_l0 | 0.96–1.08 | about 2/5 |

- On hand_affine50, EB is better in every seed (0.61–0.69).
- The text lists only cup_iid50, hand_load and fetch. **Fix:**
  - Add all nine upstream cells to `tab_tail`.
  - Replace `results.tex:54` with: "On the additive upstream cells EB's mean loss exceeds HH's in most seeds on six of seven cells (5/5 seeds on cup\_iid50, hand\_iid50 and hand\_load, ratios 1.11 to 1.64; 4/5 on cup; 3/5 on fetch), without a heavy tail except on fetch\_iid50; on hand\_affine50 EB is better in every seed (0.61 to 0.69)."
  - Decision list item 1 can then say "EB was worse than HH in most seeds on six of seven additive cells".

**N3. P1 overclaims** (`intro.tex:21`, `discussion.tex:26`).
- `tab_p1` shows HH 5.34 points below K*_lm on the saturating cell and 3.74 below on the deadzone cell. HH and EB are also 1.0–1.5 below on four more cells.
- The intro's "HH with a fitted nugget comes close to a privileged kernel oracle" is not accurate on these cells.
- The discussion's "P1 failed because privileged references were treated as ceilings and Q* was flawed" leaves out that HH falls short where the basis is misspecified.
- **Fix:**
  - Intro: "On nine cells with two drivers, HH with a fitted nugget is within 1.1 points of, or above, a privileged kernel oracle on seven cells and 3.7 to 5.3 points below it on the two cells with a misspecified basis; the oracle is not a ceiling."
  - Discussion: "P1 failed because Q* was flawed, because K*_lm is not a ceiling, and because HH fell 3.7 to 5.3 points short of it on the two misspecified cells."

**N4. Rank asymmetry overclaim** (`results.tex:34`).
- "their agreement under Gaussian drivers shows that the privileged rank does not by itself produce an advantage" is too strong.
- Under Gaussian drivers the Bayes rule is linear, so the control tests only the linear part. It does not test whether knowing R is what lets the sparse mixture prior work on the P cells.
- **Fix:** "Their agreement under Gaussian drivers shows that the rank difference does not change the linear part of the predictor; it does not test whether the correct rank is needed for the mixture prior (Section 8)."

**N5. Abstract still says "registered before the experiments"** (`main.tex:33`, B5 leftover).
- **Fix:** "Six predictions were registered before the new runs; two concern cells on which some arms had been evaluated earlier."

**N6. Journal format and fit (IJAR).**
- **Highlights:** Elsevier caps each at 85 characters including spaces. Three exceed it (87, 104, 100). Suggested replacements:
  - "Residual reuse is the identity member of a nested family of predictors" (71)
  - "Zero-command sign ambiguity needs both s and |s| in the model class" (66)
  - "Empirical Bayes gains on sparse-driver cells but fails on a few parents" (71)
- **Abstract:** 321 words. Check the IJAR Guide for Authors; most Elsevier journals cap abstracts at about 250 words. Candidates to cut: the replication-free sentence "Residual reuse adds the observed residual…", and "Empirical Bayes also has a practical weakness."
- **Scope:** the paper never uses the vocabulary or literature that IJAR readers expect. Propositions 1(c)–(d) and 2 are partial-identification results, giving identified sets for the cross-kernel and a minimax rule over them. Add two or three sentences to Section 2.2 relating them to partial identification and to bounds on counterfactual quantities. Possible citations: Manski's partial-identification monograph (2003); Balke and Pearl's bounds (JASA 1997); Tian and Pearl's probabilities of causation (2000); and work treating counterfactual bounds with credal networks (e.g. Zaffalon, Antonucci and Cabañas). Verify each before adding.
- **Overfull tables:** fix the two flagged in `main.log` (arms table and theory-status table) with `\resizebox` or narrower `p{}` columns.

**N7. Smaller consistency items.**
- **Arms-table placement.** `setup.tex:33` and `appendix_rest.tex:32–33` describe HH_b and HH identically ("eight context bins … rank 4 and four restarts"). Only the arms table (Appendix C) says that HH adds the nugget. Since the symbols are used throughout the main text, move `tab:arms` into Section 3 or Section 5.1, or add the sentence "HH is HH_b with the nugget below" at `setup.tex:33`.
- **"No comparable tail" for HH** (`results.tex:56`). HH's top-1 % share is 17 % on cup_iid50, which equals EB's 16 %. Soften to "HH shows no tail of this size (at most 17 per cent of its loss in its five worst parents)".
- **Rotation standard deviation** (`results.tex:61`). "a sample standard deviation of 83 over the three seeds" is computed for the +J world only (−44.0, 99.8, −42.6). Say "in the world I+x₁J".
- **Leftover project vocabulary.** "Stage-2" appears in the main text (`setup.tex:39`, `protocol.tex:9,18`, `results.tex:13,15`, `theory.tex:102`, `discussion.tex:36`). Rename it once, e.g. "two-driver (D2) cells", and use that name throughout, including the `tab_r1`, `tab_ceiling` and figure captions.
- **Bibliography.** bibtex warns of empty pages for buesing2019cfgps, oberst2019gumbel and neklyudov2023actionmatching. Add the PMLR pages for the two ICML papers. anderson1956 and robbins1956 pages are still flagged unverified in `refs_verification.md`.

**N8. AI tools and language models.**
- None in `main.tex`, `sections/*.tex`, `tables/*.tex`, `refs.bib` (only the arXiv category "cs.AI"), the PDF text, or the PDF metadata.
- The commit history is clean.
- The data-availability statement points to the public `paper_cf` directory, which also contains `REVIEW_round1.md`, `REVIEW_response.md`, `PLAN.md` and this file. Consider removing internal review files from the public directory before submission.
- Before submission, check the journal's current list of mandatory declarations (round-1 M14).

---

## 5. Prioritised list of remaining fixes

1. **(N1) Fix "Appendix Appendix X" and "Section Appendix A.6".** Replace `Appendix~\ref{app:…}` with `\ref{app:…}` and `Section~\ref{app:headroom}` with `\ref{app:headroom}` in all files listed in N1. Recompile and grep the PDF text.
2. **(N2) Complete the EB-versus-HH picture on upstream cells.** Add hand_iid50, cup, hand_l0 and hand_affine50 to `tab_tail`. Replace `results.tex:54` and decision-list item 1 with the wording in N2.
3. **(N3) Correct the P1 statements** in `intro.tex:21` and `discussion.tex:26` with the wording in N3.
4. **(N5) Abstract registration wording:** "Six predictions were registered before the new runs; two concern cells on which some arms had been evaluated earlier."
5. **(N4) Rank-asymmetry sentence** at `results.tex:34`, wording in N4.
6. **(N6) Elsevier format:**
   - Shorten highlights to 85 characters or fewer (suggested lines in N6).
   - Bring the abstract to the IJAR limit.
   - Fix the two overfull appendix tables.
   - Add a short partial-identification paragraph to Section 2.2.
7. **(B10/I5 leftover)** In `setup.tex:33` and `appendix_rest.tex:49`, write the HH transport as $\hat G(a')(\hat G(a)^\top\hat G(a)+nI_4)^{-1}\hat G(a)^\top\varrho$ (lift rank 4). Add "HH is HH$_{\mathrm b}$ with the nugget below".
8. **(T1–T4) Theory precision:**
   - Prop. 1(e): add "(with N known when j or k is 0)".
   - Prop. 3(c): "If $\kappa_3(\xi_1)\ne0$ (so $\xi_1$ is not symmetric) …", and fix or remove the sign of the cumulant change.
   - Prop. 2: begin the minimax sentence with "In this case ($d=1$),".
   - Abstract: add "for Gaussian disturbances" and "when the products $\psi_j\psi_k$ are linearly independent".
9. **(N7) Small items:**
   - "no tail of this size" for HH.
   - Name the rotation world for the standard deviation.
   - Rename "Stage-2" throughout.
   - Drop "read in their appendix" (`discussion.tex:24`).
   - Add the PMLR pages.
10. **(N8)** Remove internal review and plan files from the public `paper_cf` directory, and complete the journal's mandatory declarations at submission.

With items 1–6 done, the manuscript is ready to submit.
