# Submission metadata

- Journal: Machine Learning (Springer)
- Title: What factual data identify about counterfactual transport: risk bounds and minimax rules for linear counterfactual prediction
- Author: Quang-Vinh Dang, British University Vietnam, Hung Yen, 160000, Vietnam
- Email: vinh.dq4@buv.edu.vn
- ORCID: 0000-0002-3877-8024
- Article type: original research

## Abstract (248 words)

A robot has an unknown actuator fault. We pushed with one command and saw a deviation. What would the same fault have done under another command? In a linear random-coefficient model with a known action basis, the best linear predictor needs the cross-action kernel, and factual data do not determine it: two worlds with the same factual data can give opposite counterfactuals. The usual moment estimator ends in a nonconvex factorisation, and its counterfactual moves by up to 50 points of transport share between random restarts. We show that factual second moments identify exactly the symmetric part of the kernel, and that the free skew part lies in a computable convex set. This gives a deterministic symmetric rule whose risk is identified, sharp risk intervals for every linear rule, a minimax-regret refinement, and an algorithm with split-sample certificates. On fresh replicates of four simulator cells with gain and rotation faults, the symmetric and regret rules agree within about one point of transport share (the fraction of the gain over an outcome-blind rule), vary by at most 0.31 points across fit seeds, and exceed the mean single restart of the classical predictor by 2.5 to 13.7 points. On eleven earlier cells they at best tie it. Split-sample bounds have strict coverage 0.79 to 0.94 and noise-aware coverage 0.92 to 0.97 after context reweighting; the noise-aware rule, which allows 1.645 standard errors of the measured risk, was adopted after strict coverage failed. Many pre-specified criteria failed, and we report them.

## Keywords

counterfactual prediction; partial identification; minimax regret; random-coefficient models; semidefinite programming; world models

## Files

- main.tex, main.pdf, main_flat.tex: manuscript (main_flat.tex inlines the tables and the TikZ figure sources, built by flatten.py) (Springer Nature sn-jnl class, Math and Physical Sciences numbered style)
- supplementary.tex, supplementary.pdf: supplementary material
- refs.bib: bibliography; refs_check.md records the verification of each entry
- figs/, tables/: figures and tables. Data figures and tables are generated from the result files by make_figs.py and make_tables.py. The conceptual figures are TikZ sources in figs/tikz/, compiled by build_tikz.sh. check_fig1.py verifies the two worlds of Figure 1.
- cover_letter.txt
