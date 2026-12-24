"""Third round: (1) statistics / pharmacometrics strand E, (2) deeper pages of the core queries, (3) backward and forward
citation chasing from seed papers. Usage: python search3.py <cache_with_abstracts.csv>. Writes records3.csv, search_log3.csv."""
import csv, json, re, sys, time, urllib.parse, urllib.request, xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
E_OA = ["treatment-by-patient interaction repeated crossover individual response variance components",
 "individual response to treatment true variability replicate crossover design reliability",
 "variance ratio meta-analysis treatment effect heterogeneity individual response",
 "personalised medicine maximum possible benefit treatment effect heterogeneity upper bound",
 "aggregated N-of-1 trials heterogeneity of treatment effects shrinkage estimate individual effect",
 "subject-by-formulation interaction individual bioequivalence replicate design",
 "interoccasion variability pharmacokinetics individual prediction limit",
 "reliability of individual treatment effect estimates test-retest",
 "noise ceiling explainable variance model evaluation repeated measurements",
 "limits of predictability individual treatment response prediction validation repeated treatment episodes",
 "calibration for benefit discrimination individualized treatment effect prediction C-for-benefit",
 "response heterogeneity trainability exercise replicate individual differences standard deviation of individual responses",
 "personalized model versus population model glucose prediction individual improvement",
 "digital twin validation real patients treatment change prediction prospective",
 "cardiac digital twin predict individual response therapy validation patients",
 "tumor digital twin patient-specific treatment response prediction prospective validation",
 "Bayesian forecasting model-informed precision dosing predictive performance versus population prediction",
 "digital twin critical care patient-specific ventilation prediction validation",
 "robot policy evaluation repeated trials statistical reproducibility real world",
 "sim-to-real gap repeatability real robot experiments replicate variability ground truth"]
E_PMC = ['TITLE_ABS:("digital twin" AND ("within-subject" OR "within-patient" OR crossover OR "N-of-1"))',
 'TITLE_ABS:("digital twin" AND ("population model" OR "population average" OR "one-size-fits-all") AND (accuracy OR error))',
 'TITLE_ABS:(("treatment-by-patient" OR "patient-by-treatment" OR "treatment by patient") AND interaction)',
 'TITLE_ABS:("replicate crossover" OR "replicated crossover" OR "repeated crossover")',
 'TITLE_ABS:("individual response" AND "variance components" AND treatment)',
 'TITLE_ABS:("digital twin" AND (counterfactual OR "what-if") AND (patients OR participants))']
AX = ['abs:"digital twin" AND abs:patient', 'abs:"digital twin" AND abs:counterfactual', 'abs:"world model" AND abs:counterfactual',
 'abs:"world model" AND abs:"policy evaluation" AND abs:robot', 'abs:"digital twin" AND abs:"treatment effect"',
 'abs:"individual treatment effect" AND abs:validation', 'abs:"treatment effect heterogeneity" AND abs:crossover',
 'abs:"noise ceiling"', 'abs:"n-of-1"', 'abs:"virtual cell" AND abs:evaluation', 'abs:"action-conditioned" AND abs:"world model" AND abs:evaluation',
 'abs:"personalized" AND abs:"population" AND abs:"digital twin"']
SEEDS = ["10.48550/arxiv." + s for s in "2604.01325 2301.07210 2610.30577 2612.26425 2610.09194 2611.22537 2607.21667 2606.10934 2605.05051 2405.05941 1912.06321 2506.07469".split()] + [
 "10.1038/s41746-025-01447-y", "10.1001/jama.2023.3322", "10.1016/j.ajcnut.2024.10.007", "10.1109/tbme.2023.3286856",
 "10.1093/jn/nxab227", "10.1152/japplphysiol.00485.2025", "10.1038/s41746-025-01679-y", "10.1113/ep093894"]
UA = {"User-Agent": "litsearch/1.0"}; NS = {"a": "http://www.w3.org/2005/Atom", "o": "http://a9.com/-/spec/opensearch/1.1/"}
def get(u):
    for k in range(4):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=50).read()
        except Exception as e: err = e; time.sleep(3 * (k + 1))
    raise err
OA = "https://api.openalex.org/works"
SEL = "id,title,publication_year,doi,cited_by_count,abstract_inverted_index"
def row(tag, w):
    ab = " ".join(x for _, x in sorted((p, k) for k, v in (w.get("abstract_inverted_index") or {}).items() for p in v))
    return (tag, w.get("title") or "", w.get("publication_year"), w.get("doi") or w["id"], w.get("cited_by_count"), ab)
def oa(q):
    j = json.loads(get(OA + "?" + urllib.parse.urlencode({"search": q, "per-page": 60, "select": SEL})))
    return [("openalex", q, j["meta"]["count"], len(j["results"]))], [row("E|" + q, w) for w in j["results"]]
def pmc(q):
    j = json.loads(get("https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(dict(query=q, format="json", pageSize=100, resultType="core"))))
    R = j["resultList"]["result"]
    return [("europepmc", q, j["hitCount"], len(R))], [("E|" + q, r.get("title", ""), r.get("pubYear"), "https://doi.org/" + r["doi"] if r.get("doi") else r["source"] + ":" + r["id"], r.get("citedByCount"), re.sub("<[^>]+>", "", r.get("abstractText", ""))) for r in R]
def seed(d):
    w = json.loads(get(OA + "/doi:" + d)); wid = w["id"].split("/")[-1]; out, log = [], []
    refs = [x.split("/")[-1] for x in w.get("referenced_works", [])]
    for i in range(0, len(refs), 50):
        out += [row("ref-of|" + d, x) for x in json.loads(get(OA + "?" + urllib.parse.urlencode({"filter": "openalex:" + "|".join(refs[i:i+50]), "per-page": 50, "select": SEL})))["results"]]
    log.append(("backward", d, len(refs), len(out)))
    j = json.loads(get(OA + "?" + urllib.parse.urlencode({"filter": "cites:" + wid, "per-page": 100, "select": SEL}))); c = [row("cites|" + d, x) for x in j["results"]]
    log.append(("forward", d, j["meta"]["count"], len(c)))
    return log, out + c
def safe(f):
    def g(a):
        try: return f(a)
        except Exception as e: return [(f.__name__, a, "FAILED " + str(e)[:60], 0)], []
    return g
rows, log = [], []
with ThreadPoolExecutor(4) as ex:
    fs = [ex.submit(safe(f), a) for f, L in ((oa, E_OA), (pmc, E_PMC), (seed, SEEDS)) for a in L]
    for q in AX:
        try:
            t = ET.fromstring(get("https://export.arxiv.org/api/query?" + urllib.parse.urlencode(dict(search_query=q, max_results=200, sortBy="relevance"))))
            es = t.findall("a:entry", NS); log.append(("arxiv", q, t.findtext("o:totalResults", "?", NS), len(es)))
            rows += [("deep|" + q, re.sub(r"\s+", " ", e.findtext("a:title", "", NS)), e.findtext("a:published", "", NS)[:4], "arXiv:" + e.findtext("a:id", "", NS).split("/abs/")[-1], "", re.sub(r"\s+", " ", e.findtext("a:summary", "", NS))) for e in es]
        except Exception as e: log.append(("arxiv", q, "FAILED " + str(e)[:60], 0))
        time.sleep(3)
    for f in fs: l, o = f.result(); log += l; rows += o
key = lambda t: re.sub(r"\W+", "", re.sub("<[^>]+>", "", t).lower())
old = {key(r["title"]) for f in ("records.csv", "records2.csv") for r in csv.DictReader(open(f))}
new = {}
for r in rows:
    k = key(r[1])
    if k and k not in old:
        if k in new: new[k][6] += 1
        else: new[k] = [*r, 1]
H = "found_by title year id cites abstract hits".split()
for p, cols in ((sys.argv[1], H), ("records3.csv", [h for h in H if h != "abstract"])):
    w = csv.DictWriter(open(p, "w", newline=""), cols, extrasaction="ignore"); w.writeheader(); w.writerows(dict(zip(H, v)) for v in new.values())
w = csv.writer(open("search_log3.csv", "w", newline="")); w.writerow("source query total_hits retrieved".split()); w.writerows(log)
print("retrieved", len(rows), "new unique", len(new)); [print(l) for l in log]
