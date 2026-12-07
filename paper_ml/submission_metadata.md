# Submission metadata

- Journal: Machine Learning (Springer)
- Title: What factual data identify about counterfactual transport: risk bounds and minimax rules for linear counterfactual prediction
- Author: Quang-Vinh Dang, British University Vietnam, Hung Yen, 160000, Vietnam
- Email: vinh.dq4@buv.edu.vn
- ORCID: 0000-0002-3877-8024
- Article type: original research

## Abstract (248 words)

Counterfactual prediction asks what an action would have produced had the same hidden disturbance acted. In a linear random-coefficient model with a known action basis, the factual laws leave the cross-action kernel only partly determined. We show that factual second moments identify exactly its symmetric part. The rule built on that part alone, the symmetric rule, is a closed form, is deterministic, and has a counterfactual risk that factual data identify, so it can be certified exactly. It removes the dependence of the classical random-coefficient predictor on the restart of its factorisation. Every other linear rule has a sharp risk interval computed by a semidefinite program, and the minimax-regret rule, the Chebyshev centre of the identified skew set, is a refinement. Some restriction linking the actions is unavoidable, so we treat the basis as a falsifiable assumption. On fresh replicates of four simulator cells with gain and actuator-rotation faults, the symmetric and regret rules agree within about one point of transport share (the fraction of the gain over an outcome-blind rule), vary by at most 0.31 points across fit seeds, and exceed the mean single restart of the classical predictor by 2.5 to 13.7 points. On eleven earlier cells they at best tie it. Split-sample risk bounds have strict coverage 0.79 to 0.94 and noise-aware coverage 0.92 to 0.97 after context reweighting; the noise-aware rule, which allows 1.645 standard errors of the measured risk, was adopted after strict coverage failed. Many pre-specified criteria failed, and we report them.

## Keywords

counterfactual prediction; partial identification; minimax regret; random-coefficient models; semidefinite programming; world models

## Files

- main.tex, main.pdf, main_flat.tex: manuscript (main_flat.tex inlines the tables, built by flatten.py) (Springer Nature sn-jnl class, Math and Physical Sciences numbered style)
- supplementary.tex, supplementary.pdf: supplementary material
- refs.bib: bibliography; refs_check.md records the verification of each entry
- figs/, tables/: figures and tables generated from the result files by make_figs.py and make_tables.py
- cover_letter.txt
