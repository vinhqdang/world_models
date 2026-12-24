# Digital twins and physical AI

New research line, separate from the counterfactual second-moment papers.

- `litreview/`: protocol, search scripts, records (without abstracts) and `LITREVIEW.md`
- `pilot/`: feasibility check on CGMacros (PhysioNet, CC BY-NC-SA 4.0). Data are not stored here.
  `python extract_meals.py <csv_dir> meals.csv`, then `python variance_components.py meals.csv <csv_dir>/bio.csv`
- `power/`: pre-specified power simulation (`DESIGN.md`, `simulate.py`, `RESULTS.md`)
- `DATA_CHECK.md`: what the AIDE T1D and FLAIR public files can and cannot support
- `NOVELTY.md`: novelty check for the "does an individual effect exist?" direction
