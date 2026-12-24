# Step 1: is the principal result new?

Search: `search.py` (22 OpenAlex and 16 arXiv queries; 658 and 59 unique records, filtered by title and abstract), 16 further targeted
OpenAlex queries, citation lists of two papers, and web searches. Papers marked * were opened and their relevant sections read; the
others were judged on abstracts. None of the five closest papers is cited in the submitted manuscript.

| Result in the manuscript | Closest prior work | What it already gives | What is left |
|---|---|---|---|
| Theorem 1(1), identified set = PSD cone within an affine space | G'Sell, Shen-Orr, Tibshirani 2013* (10.1007/s00180-013-0451-4); Waghmare, Panaretos 2022 (10.1214/22-aos2228) | the same object for pairs never observed together; all completions of a partly known covariance kernel | the case of one action per unit linked by a finite basis |
| Theorem 1(3), a linear functional is identified iff it is orthogonal to the null space | Chen 2026* (arXiv 2610.41722, 30 Oct 2026) | the same criterion for covariance functionals under a known linear map | nothing in the principle; the map differs |
| Basis extrapolation from the diagonal | Lin, Wang, Zhong 2020* (10.1093/biomet/asaa088) | a basis carries covariance information from the observed near-diagonal region to the rest | strictly one point per unit, vector outcomes, the unidentified skew part |
| Theorem 2, Corollary 1: linear rules whose prediction risk is identified | none found | - | the characterisation; short linear algebra once Theorem 1(3) is known |
| Proposition 1, unknown equal noise forces a half-shrinkage symmetric part | none found | - | the statement; short |
| Theorem 3, sharp interval by semidefinite programs | G'Sell et al. 2013* | sharp range, by semidefinite programs, of a predicted value over the identified set; affine functionals mentioned in the discussion | risk in place of predicted value; dual certificate |
| Theorems 4 and 5, minimax rule | Liu et al. 2026* (arXiv 2611.18970, 13 Nov 2026); Eldar 2005 and related (cited) | maximin linear rule over the unidentified cross-arm covariance, least-favourable coupling, semidefinite program, inference | many actions through a basis; the explicit projection form under A1-A2 |
| Certificate | Waudby-Smith, Ramdas (cited) | the bound | the application |

## Verdict
Partial pass, weaker than the manuscript implies. Theorem 2 and Proposition 1 were not found elsewhere, but they are short consequences
of a criterion that is not new. The identified set, the intervals and the robust rule each have close prior or concurrent
work. A paper resting on theory alone would face the same objection as at Statistics and Computing, now with specific references.
The table status "new" for Theorem 1 and Theorem 3 must be changed in any future version.

Limits: absence of a match is not proof of novelty; Web of Science, Scopus and MathSciNet were not available. Quantitative genetics
(reaction norms across disjoint environments) was searched but only on abstracts.
