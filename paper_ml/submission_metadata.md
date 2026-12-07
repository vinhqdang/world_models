# Submission metadata

- Journal: Machine Learning (Springer)
- Title: What factual data identify about counterfactual transport: risk bounds and minimax rules for linear counterfactual prediction
- Author: Quang-Vinh Dang, British University Vietnam, Hung Yen, 160000, Vietnam
- Email: vinh.dq4@buv.edu.vn
- ORCID: 0000-0002-3877-8024
- Article type: original research

## Abstract (236 words)

Counterfactual prediction asks what an action would have produced had the same hidden disturbance acted. In a linear random-coefficient model with a known action basis, the factual laws leave the cross-action kernel only partly determined. We show that factual second moments identify exactly its symmetric part. Hence the counterfactual risk of residual reuse and of every symmetric linear rule is identified from factual data, and every other linear rule has a sharp risk interval that a semidefinite program computes together with a dual certificate. The minimax-risk rule is an explicit projection, and the minimax-regret rule is the Chebyshev centre of the identified skew set. The regret rule replaces the arbitrary factorisation and restart of the classical random-coefficient best linear unbiased predictor by a deterministic convex program. Some restriction linking the actions is unavoidable, since without one the blind rule is minimax. We therefore treat the basis as a falsifiable assumption and handle uncertainty about it by unions of candidate bases, tests of fit and sensitivity curves. On four simulator cells with gain and actuator-rotation faults, the regret rule has seed standard deviation below 0.31 points, matches or beats the shipped predictor, and exceeds the typical single restart by 3 to 14 points of transport share on fresh data, under a criterion fixed in advance. Split-sample bounds reach noise-aware coverage of 0.92 to 0.97 after reweighting for context shift. Several pre-registered predictions failed, and we report them.

## Keywords

counterfactual prediction; partial identification; minimax regret; random-coefficient models; semidefinite programming; world models

## Files

- main.tex, main.pdf: manuscript (Springer Nature sn-jnl class, Math and Physical Sciences numbered style)
- supplementary.tex, supplementary.pdf: supplementary material
- refs.bib: bibliography; refs_check.md records the verification of each entry
- figs/, tables/: figures and tables generated from the result files by make_figs.py and make_tables.py
- cover_letter.txt
