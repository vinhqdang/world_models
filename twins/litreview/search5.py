"""Fifth round: novelty of a pre-twin check that an individual treatment effect exists.
Abstracts stay in the output file, not in the repo."""
import csv, json, re, sys, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
OA = ["is there treatment effect heterogeneity to predict before building personalized model",
 "digital twin necessary condition individual treatment effect heterogeneity exists",
 "when is personalization worthwhile treatment effect variance test n-of-1 repeated crossover",
 "upper bound value of individualized treatment rule from variance of individual treatment effects",
 "confidence interval variance component near zero boundary treatment by patient interaction",
 "confidence interval heritability near boundary valid inference reliability near zero",
 "limits to predicting individual treatment response repeated crossover variance components",
 "maximum achievable accuracy individual treatment effect prediction irreducible noise bound",
 "sample size replicate crossover detect treatment by patient interaction variance",
 "micro-randomized trial between-person heterogeneity treatment effect variance test",
 "type 1 diabetes individual response automated insulin delivery heterogeneity randomized crossover variance",
 "predictive low glucose suspend individual heterogeneity effect", 
 "personalized treatment benefit upper limit replicate crossover trials precision medicine meta-analysis",
 "attenuation-corrected correlation confidence interval low reliability weak identification Fieller",
 "digital twin validation individual treatment effect reliability uncertainty framework",
 "no evidence individual response differences true interindividual variability trial digital twin"]
AX = ['abs:"digital twin" AND abs:"treatment effect" AND abs:heterogeneity', 'abs:"digital twin" AND abs:"n-of-1"',
 'abs:"noise ceiling" AND abs:"treatment effect"', 'abs:"individual treatment effect" AND abs:crossover',
 'abs:"n-of-1" AND abs:heterogeneity AND abs:variance', 'abs:"variance component" AND abs:boundary AND abs:"confidence interval"',
 'abs:personalization AND abs:"variance" AND abs:"micro-randomized"', 'abs:"value of personalization" OR abs:"benefit of personalization"',
 'abs:"treatment effect heterogeneity" AND abs:"upper bound" AND abs:variance', 'abs:"digital twin" AND abs:"average patient"']
PM = ['TITLE_ABS:("digital twin" AND ("treatment effect heterogeneity" OR "heterogeneity of treatment effect" OR "interindividual"))',
 'TITLE_ABS:(("treatment-by-patient interaction" OR "patient-by-treatment interaction" OR "treatment by patient interaction"))',
 'TITLE_ABS:(("true individual response" OR "true interindividual") AND (crossover OR "n-of-1" OR replicate))',
 'TITLE_ABS:(("n-of-1") AND ("heterogeneity of treatment effect*" OR "treatment effect heterogeneity"))',
 'TITLE_ABS:((diabetes OR insulin) AND ("treatment effect heterogeneity" OR "individual response*") AND crossover AND glucose)',
 'TITLE_ABS:(("personalised" OR "personalized") AND ("variance ratio" OR "variance components") AND "treatment response")']
def get(u):
    for k in range(4):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "lit-search/1.0"}), timeout=40).read()
        except Exception as e: err = e; time.sleep(3 * (k + 1))
    print("FAILED", u[:120], err); return None
q = urllib.parse.quote
def oa(s):
    b = get(f"https://api.openalex.org/works?search={q(s)}&per-page=50&filter=from_publication_date:2008-01-01"); out = []
    for w in json.loads(b)["results"] if b else []:
        a = w.get("abstract_inverted_index") or {}
        t = " ".join(x for _, x in sorted((i, k) for k, v in a.items() for i in v))
        out.append((w["title"], w["publication_year"], w.get("doi") or w["id"], t))
    return out
def pm(s):
    b = get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={q(s)}&format=json&resultType=core&pageSize=100")
    return [(r.get("title"), r.get("pubYear"), r.get("doi") or r["id"], re.sub("<[^>]+>", " ", r.get("abstractText", ""))) for r in json.loads(b)["resultList"]["result"]] if b else []
def ax(s):
    b = get(f"https://export.arxiv.org/api/query?search_query={q(s)}&max_results=60&sortBy=submittedDate"); time.sleep(3)
    n = "{http://www.w3.org/2005/Atom}"
    return [(" ".join(e.find(n + "title").text.split()), e.find(n + "published").text[:4], e.find(n + "id").text, " ".join(e.find(n + "summary").text.split())) for e in ET.fromstring(b).findall(n + "entry")] if b else []
if __name__ == "__main__":
    # python search5.py <out.csv> <OpenAlex|EuropePMC|arXiv>; one process per source so they can run together
    src = sys.argv[2]; f, qs, k = {"OpenAlex": (oa, OA, 4), "EuropePMC": (pm, PM, 4), "arXiv": (ax, AX, 1)}[src]
    with ThreadPoolExecutor(k) as p: rs = list(p.map(f, qs))
    rows = [(src, q0, *r) for q0, x in zip(qs, rs) for r in x]
    csv.writer(open(sys.argv[1], "w", newline="")).writerows([("source", "query", "title", "year", "id", "abstract")] + rows)
    for q0, r in zip(qs, rs): print(src, q0, len(r), sep=" | ")
