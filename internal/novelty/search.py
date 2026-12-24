"""Novelty search for the principal result (identified-risk linear rules from factual second moments).
python search.py <out.csv> <OpenAlex|arXiv>. Abstracts stay in the output file, outside the repository."""
import csv, os, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../twins/litreview"))
from search5 import oa, ax
OA = ["partial identification cross-covariance of random coefficients prediction positive semidefinite second moments",
 "estimable quadratic functionals covariance components multivariate linear mixed model unidentified cross-covariance prediction",
 "best linear unbiased predictor unidentified covariance parameters prediction identifiable mixed model",
 "asymmetric cross-covariance not identified multivariate random regression reaction norm genetic",
 "multi-trait reaction norm model antisymmetric covariance intercept slope across traits identifiability",
 "multivariate asymmetric cross-covariance geostatistics coregionalization antisymmetric component cokriging",
 "statistical matching uncertainty positive semidefinite unidentified covariance prediction regression minimax",
 "data fusion regression partially identified covariance matrix completion prediction risk bounds",
 "sharp bounds linear prediction coefficient moments from two samples variables never jointly observed",
 "bounds counterfactual mean squared error partially identified joint distribution potential outcomes multivariate",
 "identified risk invariant prediction rule partial identification decision linear functional identified set",
 "minimax regret linear predictor partially identified covariance spectrahedron",
 "potential outcomes joint covariance unidentified multivariate outcome multiple treatments semidefinite bounds",
 "random coefficients covariance identification single cross-section each unit observed once multivariate outcome",
 "robust cokriging unknown cross-covariance positive semidefinite completion minimax predictor",
 "robust Kalman filter unknown correlation covariance intersection optimal bounds cross-covariance",
 "noise covariance unidentified signal noise decomposition minimax linear estimator shrink one half",
 "Wiener filter unknown signal noise covariance split identified sum minimax",
 "counterfactual prediction unobserved unit disturbance shared across treatments Gaussian process covariance unidentified",
 "partial transpose covariance matrix identifiability symmetric part cross covariance statistics",
 "cross-world covariance potential outcomes linear predictor bounds semidefinite programming",
 "optimal transport covariance only marginals known counterfactual coupling Gaussian Bures bounds prediction"]
AX = ['abs:"cross-covariance" AND abs:"partially identified"', 'abs:"identified set" AND abs:"semidefinite" AND abs:prediction',
 'abs:"potential outcomes" AND abs:"positive semidefinite" AND abs:bounds', 'abs:counterfactual AND abs:"second moments"',
 'abs:counterfactual AND abs:"semidefinite program" AND abs:bounds', 'abs:"random coefficient" AND abs:covariance AND abs:identification AND abs:multivariate',
 'abs:"data fusion" AND abs:"partial identification" AND abs:covariance', 'abs:"statistical matching" AND abs:"covariance"',
 'abs:"cross-world" AND abs:covariance', 'abs:"unidentified" AND abs:"linear predictor"', 'abs:"minimax regret" AND abs:"partial identification" AND abs:prediction',
 'abs:"covariance intersection" AND abs:"optimal"', 'abs:"identified set" AND abs:spectrahedron', 'abs:"moment inequality" AND abs:"best linear prediction"',
 'abs:"best linear prediction" AND abs:"partial identification"', 'abs:counterfactual AND abs:"Gaussian process" AND abs:unidentified']
if __name__ == "__main__":
    src = sys.argv[2]; f, qs, k = (oa, OA, 4) if src == "OpenAlex" else (ax, AX, 1)
    with ThreadPoolExecutor(k) as p: rs = list(p.map(f, qs))
    rows, seen = [], set()
    for q, x in zip(qs, rs):
        for r in x:
            if r[2] not in seen: seen.add(r[2]); rows.append((src, q, *r))
        print(src, q, len(x), sep=" | ")
    csv.writer(open(sys.argv[1], "w", newline="")).writerows([("source", "query", "title", "year", "id", "abstract")] + rows)
    print("unique", len(rows))
