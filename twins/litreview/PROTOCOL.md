# Literature review protocol: digital twins and physical AI

Form: narrative/integrative review with a documented search. Not a systematic review: one screening pass, no independent second screener.
Search date: 2026-12-24.

## Questions
1. What do current digital twins (medical, robotic) and world models claim to predict, and for whom: population, subgroup or individual?
2. How are those predictions validated, in particular predictions under an action that was not taken?
3. Which uncertainty or identifiability guarantees exist, and under which assumptions?
4. Which public data allow a counterfactual prediction to be checked against an observed outcome?

## Strands
- A: medical digital twins and medical world models
- B: digital twins and world models for robots / physical AI
- C: validation, uncertainty, identifiability, counterfactuals
- D: public data and simulators
- E: statistics of individual response (replicate crossover, N-of-1, treatment-by-patient interaction) and reliability/noise ceilings (added in round 3)

## Sources
arXiv API, OpenAlex, PubMed (E-utilities), Europe PMC. Queries are in the scripts, records without abstracts in the CSV files.

| Round | Script | Purpose |
|---|---|---|
| 1 | `search.py` | broad search, all titles read |
| 2 | `search2.py` | targeted search on suspected gaps |
| 3 | `search3.py` | deeper retrieval, strand E, backward and forward citation chasing from 20 seeds |
| 4 | `search4.py` | novelty check for gap G1, citation chasing from 11 seeds |

Rounds 3 and 4 were reduced with a keyword filter before titles were read. The arXiv query `abs:"n-of-1"` returned unrelated records and was left out of screening. Forward citations are capped at 100 per seed. Datasets were searched in DataCite, Zenodo, figshare, JAEB and CRAN.

## Inclusion
- 2019 onwards, or older if foundational
- English
- addresses at least one question directly (method, evaluation, theory, dataset, or review)

## Exclusion
- manufacturing, building, network or city twins with no method relevant to questions 2-3
- position pieces without a method, taxonomy or evidence
- records whose existence cannot be confirmed at the source

## Reading levels (stated for every source)
full text (T) / sections (P) / abstract only (A) / figures quoted from another paper (S). No method weakness is stated for A or S sources.
