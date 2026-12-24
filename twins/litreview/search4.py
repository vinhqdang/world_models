"""Fourth round: novelty check for the leading gap (ceiling on the predictable individual part of a treatment contrast) and data leads.
Usage: python search4.py <cache_with_abstracts.csv>"""
import csv, json, re, sys, urllib.parse
from concurrent.futures import ThreadPoolExecutor
sys.argv = [sys.argv[0], sys.argv[1]]
src = open("search3.py").read().split("rows, log = [], []")[0]; exec(src)
E_OA = ["noise ceiling individual treatment effect prediction replicate crossover digital twin",
 "maximum achievable accuracy predicting individual treatment effects reliability of observed effect",
 "attenuation correction individual treatment effect prediction reliability difference scores",
 "machine learning predict individual response crossover trial validated against observed within-person effect",
 "simulator predicted versus observed individual treatment difference crossover trial type 1 diabetes virtual subject",
 "personalised prediction person-by-food interaction glucose response mixed model variance test-retest",
 "digital twin individual-level agreement predicted and observed treatment effect intraclass correlation",
 "digital twin beats population average patient-specific parameters shuffled twin control",
 "open data replicate crossover trial individual participant data blood pressure glucose exercise",
 "repeatability of real robot policy rollouts same initial condition outcome variance",
 "perturbation response prediction ceiling replicate mean baseline cell",
 "pharmacokinetic individual prediction residual interoccasion variability upper limit Bayesian forecasting accuracy"]
E_PMC = ['TITLE_ABS:("digital twin" AND ("test-retest" OR repeatability OR "noise ceiling" OR reliability) AND (patient OR individual))',
 'TITLE_ABS:(("individual treatment effect" OR "individual response") AND ("replicate" OR "replicated") AND crossover)',
 'TITLE_ABS:("virtual patient" AND "crossover" AND (validation OR predicted))',
 'TITLE_ABS:("continuous glucose" AND ("duplicate" OR "repeated" OR "replicate") AND meal AND ("within-person" OR "within-individual" OR "intraindividual"))',
 'TITLE_ABS:(("person-by-treatment" OR "participant-by-treatment" OR "subject-by-treatment" OR "participant-by-condition") AND (interaction OR variance))']
SEEDS = ["10.48550/arxiv.2612.35243", "10.1016/j.ajcnut.2026.101363", "10.21203/rs.3.rs-11558064/v1", "10.1177/0962280210379174", "10.1002/sim.6739",
 "10.1089/dia.2023.0595", "10.1002/cpt.1372", "10.1002/sim.9665", "10.48550/arxiv.2608.06002", "10.1093/aje/kwae040", "10.48550/arxiv.2502.09829"]
rows, log = [], []
with ThreadPoolExecutor(5) as ex:
    for l, o in [f.result() for f in [ex.submit(safe(f), a) for f, L in ((oa, E_OA), (pmc, E_PMC), (seed, SEEDS)) for a in L]]: log += l; rows += o
key = lambda t: re.sub(r"\W+", "", re.sub("<[^>]+>", "", t).lower())
old = {key(r["title"]) for f in ("records.csv", "records2.csv", "records3.csv") for r in csv.DictReader(open(f))}
new = {}
for r in rows:
    k = key(r[1])
    if k and k not in old:
        if k in new: new[k][6] += 1
        else: new[k] = [*r, 1]
H = "found_by title year id cites abstract hits".split()
for p, cols in ((sys.argv[1], H), ("records4.csv", [h for h in H if h != "abstract"])):
    w = csv.DictWriter(open(p, "w", newline=""), cols, extrasaction="ignore"); w.writeheader(); w.writerows(dict(zip(H, v)) for v in new.values())
w = csv.writer(open("search_log4.csv", "w", newline="")); w.writerow("source query total_hits retrieved".split()); w.writerows(log)
print("retrieved", len(rows), "new unique", len(new)); [print(l) for l in log]
