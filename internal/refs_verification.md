# Verification of paper_cf/refs.bib

Date of verification: 2026-11-29. Entries: 44 (23 arXiv records, 21 other; five arXiv items now carry venue versions). Method: arXiv entries were retrieved through the arXiv API (`export.arxiv.org/api/query?id_list=...`) and title, author list, first-submission year and primary category in refs.bib are taken from the returned record. Non-arXiv entries with a DOI were retrieved from the Crossref API (title, authors, venue, volume, issue, pages, year). Fields that no source returned are omitted from the bib file, not filled in.

Entries marked UNVERIFIED were not found in the databases used. They are classical items whose existence is not in doubt, but their bibliographic details are not confirmed here.

## arXiv entries (all returned by the API; id, title and authors match)

| key | arXiv id | first author | year | note |
|---|---|---|---|---|
| balestriero2026cwm | 2611.24778 | Balestriero | 2026 | "Counterfactual World Models: JEPAs That Reason About What If", v1 of 2026-11-18; the upstream paper. On 2026-11-29 the full text (including appendices E.5, H.1) was downloaded from arxiv.org and checked: Def. 3.1, Thm 2.2, eq. 10 (error identity), eq. 16 (fitted predictor), Prop 3.2, Thm 3.3, Thm 3.6 with the rotation construction of E.5 (eq. 56), Thm H.2 and Cor H.3, and the remarks on a known physical mechanism and on rescaling the residual with the command (Sec. 3.3, Sec. 5 item iii) |
| wu2026fork | 2611.28350 | Wu | 2026 | Fork-JEPA; abstract read |
| kim2026lookback | 2611.29259 | Kim | 2026 | REINFORCE Look Back; abstract read |
| yang2026whatif | 2611.33745 | Yang | 2026 | WhatIf; full text downloaded 2026-11-29; the abstract and contribution list state that anchoring with the average effect incurs an error equal to the conditional variance of the individual effect, which is the attribution used in the paper |
| zhang2026identifiability | 2607.22430 | Zhang | 2026 | identifiability of controlled world models; abstract read (v2) |
| zhou2026clwm | 2609.05834 | Zhou | 2026 | counterfactual latent world models; abstract read |
| qiu2026adwm | 2609.30264 | Qiu | 2026 | AD-WM; abstract read |
| desousaribeiro2025dot | 2510.08294 | De Sousa Ribeiro | 2025 | counterfactual identifiability via dynamic optimal transport; abstract read |
| nasresfahany2023nonid | 2301.09031 | Nasr-Esfahany | 2023 | counterfactual (non-)identifiability of learned SCMs; title and abstract |
| nasresfahany2023bijective | 2302.02228 | Nasr-Esfahany | 2023 | counterfactual identifiability of bijective causal models; title only, the description in the text is generic |
| tan2026nmtm | 2605.04413 | Tan | 2026 | non-monotone triangular SCMs; abstract read |
| bodik2025crossworld | 2507.12581 | Bodik | 2025 | cross-world correlation, prediction intervals for ITE; abstract read |
| bodik2026retrospective | 2603.27320 | Bodik | 2026 | retrospective counterfactual prediction; abstract read |
| jiang2021npmle | 2108.09816 | Jiang | 2021 | NPMLE for mixture of regressions; abstract read |
| soloff2021npmle | 2109.03466 | Soloff | 2021 | multivariate heteroscedastic empirical Bayes via NPMLE; abstract read |
| lim2025sliced | 2502.04654 | Lim | 2025 | sliced Wasserstein approach to random coefficient models; abstract read |
| lee2025dynamicrc | 2505.01600 | Lee | 2025 | dynamic random coefficient models; abstract read |
| liu2020forecasting | 1709.10193 | Liu | 2020 | replaced by the journal version, Econometrica 88(1), 171-201, DOI 10.3982/ECTA14952, retrieved from Crossref 2026-11-29 |
| gaillac2022adaptive | 1905.06584 | Gaillac | 2022 | replaced by the journal version, Bernoulli 28(1), 504-524, DOI 10.3150/21-BEJ1354, retrieved from Crossref 2026-11-29 |
| lu2020cfaugment | 2012.09092 | Lu | 2020 | counterfactual-based data augmentation; abstract read |
| buesing2019cfgps | 1811.06272 | Buesing | 2019 (ICLR) | counterfactually-guided policy search; title read; ICLR 2019 venue not retrieved from a database |
| oberst2019gumbel | 1905.05824 | Oberst | 2019 (ICML) | Gumbel-max SCM off-policy evaluation; title read; ICML 2019, PMLR 97, venue not retrieved from a database (pages omitted) |
| neklyudov2023actionmatching | 2210.06662 | Neklyudov | 2023 (ICML) | Action Matching; title read; the ICML 2023 venue (PMLR 202) is given from the authors' knowledge and was not retrieved from a database; the sentence in the text on the continuity equation is a general fact and the citation supports only that the method learns dynamics from marginals |

Venue versions: Liu-Moon-Schorfheide and Gaillac-Gautier were retrieved from Crossref. The ICLR/ICML venues of CF-GPS, the Gumbel-max paper and Action Matching are stated from the author's knowledge and were not found in Crossref.

## Entries with a DOI (Crossref record retrieved; title, authors, venue, year and the listed volume/pages match)

| key | DOI | note |
|---|---|---|
| hildreth1968 | 10.1080/01621459.1968.11009277 | JASA 63(322), 584-595 |
| swamy1970 | 10.2307/1913012 | Econometrica 38(2); Crossref returns only the first page (311), so the page range is omitted |
| goldberger1962 | 10.1080/01621459.1962.10480665 | JASA 57(298), 369-375 |
| robinson1991 | 10.1214/ss/1177011926 | Statistical Science 6(1), 15-32 |
| beran1992 | 10.1214/aos/1176348898 | Annals of Statistics 20(4), 1970-1984 |
| beran1996 | 10.1214/aos/1032181170 | Annals of Statistics 24(6), 2569-2592 |
| hoderlein2010 | 10.1017/S0266466609990119 | Econometric Theory 26(3), 804-837; Crossref lists the online-first year 2009, the volume year 2010 is used |
| cramer1936 | 10.1007/BF01180430 | Math. Z. 41(1), 405-414 |
| efron2011 | 10.1198/jasa.2011.tm11181 | JASA 106(496), 1602-1614 |
| kiefer1956 | 10.1214/aoms/1177728066 | Ann. Math. Statist. 27(4), 887-906 |
| attias1999 | 10.1162/089976699300016458 | Neural Computation 11(4), 803-851 |
| willsky1976 | 10.1109/TAC.1976.1101146 | IEEE TAC 21(1), 108-112 |
| burer2003 | 10.1007/s10107-002-0352-8 | Math. Programming 95(2), 329-357 |
| todorov2012 | 10.1109/IROS.2012.6386109 | IROS 2012, 5026-5033 |
| nosek2018 | 10.1073/pnas.1708274114 | PNAS 115(11), 2600-2606 |
| pearl2009 | 10.1017/CBO9780511803161 | book, 2nd edition, Cambridge University Press |
| blanke2016 | 10.1007/978-3-662-47943-8 | book, 3rd edition, Springer; Crossref record retrieved |

## Entries without a verifiable record

| key | status | what is and is not confirmed |
|---|---|---|
| isermann2006 | book; no DOI field | Crossref returns chapters of "Fault-Diagnosis Systems: An Introduction from Fault Detection to Fault Tolerance" (Springer, 2006, Isermann); the book-level record was not retrieved separately. Author, title, publisher and year are standard; marked as checked by chapter records only |
| robbins1956 | UNVERIFIED (details) | Proceedings of the Third Berkeley Symposium, volume 1. Pages 157-163 are the standard citation and were added to the bib entry; Crossref returned only a later reprint (157-164), so the pages are not confirmed from a database |
| anderson1956 | UNVERIFIED | Anderson and Rubin, "Statistical inference in factor analysis", Proceedings of the Third Berkeley Symposium, volume 5. Not found in Crossref; pages 111-150 are the standard citation and were added to the bib entry without database confirmation |

## Items dropped

- Gaillac, "posterior effects in linear random-coefficient models" (job market paper, listed in PLAN.md): no record was found in arXiv or Crossref, so no entry was written. Gaillac and Gautier (1905.06584) is cited for the neighbouring identification literature.
- Holm (1979) was not cited because no verdict in the paper depends on the Holm adjustment (all registered verdicts are evaluated on point estimates), and the record was not found in Crossref.
- Hoderlein-Klemela-Mammen and Beran et al. are cited as published; Anderson-Rubin and Robbins are the only classical items whose details remain unverified.

## Content checks

- Claims about the closest prior work were checked against abstracts (arXiv API, 2026-11-29) for: Bodik (2507.12581, 2603.27320), WhatIf, Look Back, Fork-JEPA, CLWM, AD-WM, the identifiability preprint 2607.22430, NM-TM-SCM, dynamic OT, NPMLE mixture of regressions, multivariate empirical Bayes, Lee, Lim-Ye-Han, Liu-Moon-Schorfheide, Gaillac-Gautier, Lu et al. Full texts were not re-read for this paper.
- The statement that no concurrent work relates residual reuse to BLUP or random-coefficient empirical Bayes rests on the search recorded in PLAN.md (2026-11-27) and should be repeated before submission.

## Added 2026-11-29 (revision)

| key | DOI | note |
|---|---|---|
| comon1994 | 10.1016/0165-1684(94)90029-9 | Signal Processing 36(3), 287-314; Crossref record retrieved; cited for sign indeterminacy in independent component analysis |

## Added in the second revision round (2026-11-29)

Three references were added for the partial-identification paragraph in Section 2.2. Each was retrieved from the Crossref API (title, authors, venue, volume, issue, pages, year match the bib entries). Their content is cited only for what the title and venue state: bounds on counterfactual quantities that factual data do not identify. Full texts and, for the third entry, the abstract were not read; the arXiv API returned no record for it.

| key | DOI | Crossref record |
|---|---|---|
| balke1997bounds | 10.1080/01621459.1997.10474074 | Balke and Pearl, "Bounds on Treatment Effects from Studies with Imperfect Compliance", JASA 92(439), 1171-1176, September 1997 |
| tian2000probabilities | 10.1023/A:1018912507879 | Tian and Pearl, "Probabilities of Causation: Bounds and Identification", Annals of Mathematics and Artificial Intelligence 28(1-4), 287-313, October 2000 |
| zaffalon2024counterfactual | 10.1016/j.ijar.2023.109111 | Zaffalon, Antonucci, Cabanas, Huber, Azzimonti, "Efficient computation of counterfactual bounds", International Journal of Approximate Reasoning 171, article 109111, August 2024 |

Manski's monograph "Partial Identification of Probability Distributions" (Springer, 2003, DOI 10.1007/b97478) was found in Crossref (title, publisher, year) but the record lists no author, so the book is not cited.

Proceedings pages, retrieved from the PMLR proceedings pages (citation metadata) on 2026-11-29 and now in refs.bib:

| key | PMLR record | pages |
|---|---|---|
| oberst2019gumbel | PMLR 97, v97/oberst19a | 4881-4890 |
| neklyudov2023actionmatching | PMLR 202, v202/neklyudov23a | 25858-25889 |

buesing2019cfgps (ICLR 2019) has no page numbers, so bibtex still warns of an empty pages field for it. anderson1956 and robbins1956 pages remain as listed above (standard citations, not database-confirmed).
