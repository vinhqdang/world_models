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

## Sources
arXiv API, OpenAlex, PubMed (E-utilities). Queries are in `search.py`; raw records in `records.csv`.

## Inclusion
- 2019 onwards, or older if foundational
- English
- addresses at least one question directly (method, evaluation, theory, dataset, or review)

## Exclusion
- manufacturing, building, network or city twins with no method relevant to questions 2-3
- position pieces without a method, taxonomy or evidence
- records whose existence cannot be confirmed at the source

## Reading levels (stated for every source)
full text / sections / abstract only. No method weakness is stated for abstract-only sources.
