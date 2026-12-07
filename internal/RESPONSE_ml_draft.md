# Response to REVIEW_sonnet.md

Line numbers refer to the revised `main.tex` (`m:`) and `supplementary.tex` (`s:`). New numbers are computed in `make_tables.py` (written to `tables/nums.tex` and `tables/*.tex`) and `make_figs.py`, from `results/paper/PI.json`, `PI3.json`, the `.md` reports and `raw/pi3cert_*.json`. Three points differ from the instructions or are limits of what could be checked:

1. The instruction writes `L_sym = K_s M^{-1}`. That is the symmetric solution of `LM + ML = 2 K_s` only when `K_s` and `M` commute (true in the rotation example). The paper defines `L_sym` by the Lyapunov equation (m:372, Algorithm m:439) and notes the commuting case.
2. The exploratory small-eta minimax arm equals `L_sym` on the four gain-rotation cells (cell means within 0.16 points). It does **not** equal `L_sym` on the earlier cells (between -0.03 and +11.5 points above it, the largest on the hand gain 0.8 cell). The text says so (m:546) and the attribution of the 4-13 point gap to the relaxation is stated for the gain-rotation cells only, as a hypothesis.
3. "Matches or beats the random-coefficient predictor" holds for `L_sym` on the gain-rotation cells on the five-seed mean only. On the earlier cells `L_sym` is within 2 points of HH on 4 of 11, above on 1, below by more than 2 on 6 (down to -14.2). The abstract, conclusion and discussion scope the statement accordingly.

## Blocking

**B1** Done. Abstract (m:64) reports strict 0.79 to 0.94 and noise-aware 0.92 to 0.97 together and says the noise-aware rule was adopted after strict failed. Intro (m:94) states the bound ratios (1.3 times for the regret rule on gain-rotation cells, 1.6 to 3.6 times on earlier cells). Section 8.5 (m:548-574): history of the noise-aware rule and that it accepts 1.645 se (m:550), per-cell ranges (strict 0.67 to 1.00, noise-aware 0.83 to 1.00, computed in `make_tables.py`), ratio column in `tab_cert` (regret 1.33/1.31 gain-rotation, 3.56 earlier; minimax 1.09/1.58; symmetric 1.25/2.68), real-cell `n_eff/n` (cell medians 0.11 to 0.45; all 19 cells median 0.125, minimum 0.005, median max weight 20.9 against clip 20, so the clip binds), the 20/20 ranking described as 2 no-offset cells with replicates times 5 seeds, easy test (reuse -89 to -110 against about +50), unweighted minimax under-coverage of the factual target (0.922 to 0.934) pointing to the standard error, marked undiagnosed. "Heavy-tailed weights plausible" removed. Table `tab:cert` also has strict/noise-aware columns for `L_sym`.

**B2** Done. `L_sym` is the recommended rule: abstract, intro contributions (m:85), "Which rule to use" (m:372), Algorithm symmetric mode (m:439), discussion and conclusion (m:621-631). `L_sym` columns added to `tab:fresh`, `tab:earlier`, `tab:cert` and to Figures `fig_cells`, `fig_coverage` (three panels). The regret/minimax implementation caveats are stated at m:449 (regret rule takes `K_s`, `M` from `T_c`, only the skew interval from the relaxed set, exact only as eta to 0, no guarantee claimed; minimax is the relaxed-set SDP, not the eta=0 projection; Theorem minimax(3) does not apply; Theorem plugin covers the minimax SDP only). The 4-13 point gap is attributed to the relaxation moving `K_s` and `M` using the exploratory arm, labelled exploratory and hypothesis (m:544-546); the minimax rule is described as the conservative option whose implemented version failed S2/S3/S9/V7 and is not recommended on the basis of the exploratory arm. Regret versus `L_sym` numbers: within 0.13-1.13 (initial), 0.21-0.94 (fresh) on gain-rotation cells; on earlier cells the regret rule is better by more than 1 point on 5 of 9 cells, `L_sym` on 2 (Cup rotation only 95.4 against 36.1, hand affine 91.9 against 87.8), tie on 2; worst seeds in supplementary Table S (`tab:earlymin`). Per-seed picture: HH beats the regret rule in 8 of 20 (cell, seed) pairs, by up to 12.4 (m:540).

**B3** Done. (1) Proposition falsify demoted to Procedure (m:396-402), with the statistic actually used (2-fold cross-validated paired t, one-sided 0.05), no size claimed for it, test (b) with asymptotic level at most delta via Theorem plugin(5), no "level at most delta" for the combination. (2) Breakdown corrected: compare `sqrt(B_eps) + 2 eps` with `sqrt(R_reuse)` (m:414); recomputed in `make_tables.py` by interpolating the tabulated curves: 0.023 (eps* 0.055) and 0.0048 (eps* 0.0084), against 0.026 and 0.0054; Fig. `fig_basis` vertical lines use the new value; the `B_reuse(0) = 4.48 > 3.96` relaxation explanation is in m:601 and in the supplement caption (s:267). (3) Dangling reference fixed: the sentence on "smallest non-rejected basis, union for bounds" is now in Procedure (m:396) and the experiments text. (4) Union reported as vacuous with nested larger bases, failed G4 expectation added to the supplement table (s:80, row G4b), m:593. (5) Basis experiments labelled as illustrations on two cells with exact means (m:587, abstract, discussion).

**B4** Done. Balestriero sentence deleted (not verified). Gauge form restored as Theorem set(3) with proof (m:256, proof in Appendix A); the Cauchy-Schwarz sentence in related work deleted (m:124). Lemma P1(3) restored with proof (m:219, proof of Lemma 2 in Appendix A) so Appendix B resolves. "minimises" replaces "bounds" (m:370).

**B5** Done. "Pre-registered" replaced by pre-specified (frozen in a time-stamped repository commit before the runs) throughout main, supplement, metadata and cover letter; the git-history caveat is in m:488 and s:29. Supplement verdict table completed to all 18 G items (s:80) including G1c/G1e/G2a/G2b/G2c/G4b; counts including G (m:603-619: S 4/9, V 4/7, G 7/18 met + 2 partly; total 15 met, 2 partly, 17 not of 34). "As expected" removed (m:515); lambda_min quoted in absolute values (-0.500, -0.499 against -0.500); V6 thresholds set after initial values and fresh cells reuse cell definitions, basis, pipeline (m:488, s:31).

## Should fix

S1 Done. `R̄(L) = max_S R`, `𝗏 = min_L R̄` defined (m:420 and Theorem plugin); `V` now only the query matrix, minimax value is `𝗏` / `𝗏̂`. `R̃`, `R̃_sig` defined and `φ` defined (m:407). `T_00` defined (m:717). Outcome `Y(a)` renamed `y(a)` (bold); dual certificate keeps `Y`. Mean-error coefficients `c_q` renamed `θ_s`; stability constant `c` renamed `κ`; target variance keeps `c`. Statistic `τ_stat`, `τ_b` renamed `ϑ`. Basis index `q` renamed `s` in sums; stacked size renamed `n̄`; target `S*` renamed `ς`. Assumption "A0" no longer clashes with A1-A4 (m:29).
S2 Done (m:148).
S3 Done: sentence on `D` and `D_Γ` in Proposition split (m:244).
S4 Done: Gaussian sharpness conditioned on joint Gaussianity (m:254).
S5 Done: reference to the numerical-checks table (m:281); the construction itself is unchanged in the supplement table (not exposed beyond the log).
S6 Done: Sion argument for the prior in the proof of Lemma 3 (m:667).
S7 Done: F2 described as a heuristic, not a cover (m:482).
S8 Done: vacuity of the stated bounds at the experimental eta (m:462).
S9 Done: attainment condition not available on real cells; weak duality only (m:315).
S10 Done: citations changed to Proposition union, Procedure falsify, Proposition misfit (Table status, intro).
S11 Done: "fresh replicates of the same four cells (new data, same environment family)" in abstract, intro, 8.1, 8.3, discussion.
S12 Done: baseline-is-a-random-draw caveat (m:509), per-seed picture (m:540). No stronger deterministic baseline was run (stated); not run, no new experiments.
S13 Done: interval widths and small-eta inclusion fractions reported (m:572), explanation marked untested.
S14 Done: synthetic paragraph cut to the main numbers (m:513); detail in supplement tables; the -36.1 rotation-world gap is explained as the oracle's skew coordinate in the supplement Table G1 caption.
S15 Done: one decimal throughout 8.3-8.4, sd in table and text.
S16 Done: bimodal-mean sentence (m:540).
S17 Done: the collapse is in the centre; `L_sym` scores 94.8 on that seed (m:582). Why the centre is unstable is stated as undiagnosed.
S18 Done: ratio column in `tab:cert`.
S19 Done: abstract, discussion and conclusion state strict and noise-aware figures; no "near-nominal" claim without strict.
S20 Done: S3 margins and the pilot origin of the threshold (m:544).
S21 Done: Fig. 1 caption says curves are computed, only circles measured (m:320).
S22 Done: duplicate `\bibliographystyle` removed; BibTeX has no errors or warnings.
S23 Done: Pearl address; Swamy pages 311-323; Sturm 10(4):1228-1248 (verified by search); Horodecki DOI; Eldar 2005 month (no DOI found, none added); Jung unchanged: Crelle volume 123 has no issue number, so none added.
S24 Not done (outside paper_ml/): check the repository `internal/` memos and history against the AI declaration, tag the version and archive with a DOI. The Code availability statement is kept and says nothing beyond what is true now.

## Minor

M1 Abstract (248 words) defines transport share and noise-aware coverage; "shipped predictor", "restart" jargon replaced ("classical random-coefficient predictor").
M2 Hyperref bookmark-level warnings remain (class-generated, cosmetic; not changed).
M3 Intro empirical paragraph cut to three sentences (m:94).
M4 "round" language replaced by initial study / confirmation study, explained once (m:488).
M5 S/V labels removed from the body (used only in the verdict table m:606 and the supplement).
M6 "Shipped predictor" replaced by Hildreth-Houck predictor (HH) (m:509).
M7 Cells defined in 8.1 (m:490-507) and the supplement cell table before use; earlier cells in the supplement table.
M8 Transport share defined in the abstract and intro (m:94) and 8.1 (m:511).
M9 "Fresh" qualifier added where HH comparisons are stated.
M10 V2/V3 distinction explicit (m:556).
M11 Direction of bias: "biased low, median 2.8%" (m:566).
M12 Supplement theorem numbers replaced by `xr` cross-references (`\externaldocument[M-]{main}`, s:8).
M13 Commit hashes removed from main and supplement; the repository history is referenced generically (s:29).
M14 -109.6 harmonised via `\reuseInitLo` (computed).
M15 Fig. coverage uses Wilson intervals, with the independence caveat in the caption (m:560).
M16 Seeds of earlier cells explained as retaining the original three-seed protocol (m:500); the reason for three seeds in the original protocol is not recorded in the files and is not stated.
M17 Label-to-code mapping in supplement Table `codenames` (s:136) and Code availability.
M18 `J` reference added in Theorem minimax(6).
M19 Not checked (no access): Machine Learning reference style. Class option unchanged.
M20 Declaration kept verbatim and as the only AI mention (grep over main, supplement, bib, cover letter, metadata).
M21 Cover letter and `submission_metadata.md` abstract updated.
