"""Run the documented queries and write records.csv (one row per unique title)."""
import csv, json, re, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET

ARXIV = {
 "A": ['abs:"digital twin" AND abs:patient', 'abs:"medical world model"', 'abs:"world model" AND abs:clinical',
       'abs:"digital twin" AND abs:"treatment effect"', 'abs:"digital twin" AND abs:glucose', 'abs:"digital twin" AND abs:cardiac'],
 "B": ['abs:"digital twin" AND abs:robot AND abs:"world model"', 'abs:"physical AI" AND abs:"digital twin"',
       'abs:"world model" AND abs:"policy evaluation" AND abs:robot', 'abs:"real-to-sim" AND abs:evaluation',
       'abs:"world model" AND abs:counterfactual'],
 "C": ['abs:"digital twin" AND abs:counterfactual', 'abs:"digital twin" AND abs:identifiability',
       'abs:"digital twin" AND abs:"conformal"', 'abs:"digital twin" AND abs:falsification',
       'abs:"digital twin" AND abs:"uncertainty quantification"', 'abs:"individual treatment effect" AND abs:"partial identification"',
       'abs:"individual treatment effect" AND abs:conformal', 'abs:"world model" AND abs:conformal',
       'abs:"simulator" AND abs:"partial identification"', 'abs:"sim-to-real" AND abs:"confidence"',
       'abs:"digital twin" AND abs:validation AND abs:causal'],
 "D": ['abs:"n-of-1" AND abs:"treatment effect"', 'abs:crossover AND abs:"individual treatment effect"',
       'abs:"counterfactual" AND abs:benchmark AND abs:"physical"', 'abs:"continuous glucose" AND abs:dataset'],
}
OPENALEX = {
 "A": ["digital twin patient-specific treatment prediction validation", "medical world model", "in silico trial virtual cohort credibility"],
 "B": ["digital twin robot manipulation policy evaluation", "world model robot simulation evaluation real correlation"],
 "C": ["digital twin counterfactual causal inference", "digital twin verification validation uncertainty quantification",
       "individual treatment effect joint distribution potential outcomes bounds", "conformal inference counterfactuals individual treatment effects"],
 "D": ["crossover trial individual treatment response heterogeneity replicate", "digital twin type 1 diabetes simulator replay counterfactual"],
}
PUBMED = {
 "A": ['"digital twin"[ti] AND (validation[tiab] OR personalized[tiab]) AND treatment[tiab]', '"world model"[tiab] AND (medical[tiab] OR clinical[tiab])'],
 "C": ['"digital twin"[tiab] AND (counterfactual[tiab] OR causal[tiab])', '"digital twin"[tiab] AND "uncertainty quantification"[tiab]'],
 "D": ['("replicate crossover"[tiab] OR "n-of-1"[tiab]) AND "individual response"[tiab]', '"digital twin"[tiab] AND "type 1 diabetes"[tiab]'],
}
rows, log = {}, []

def get(u):
    for k in range(5):
        try:
            return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "litsearch/1.0"}), timeout=60).read()
        except Exception as e:
            err = e; time.sleep(6 * (k + 1))
    print("FAILED", u[:120], err); return None

def add(strand, src, q, title, year, ident, venue, cites, abstract):
    title = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", title or "")).strip()
    if not title: return
    r = rows.setdefault(re.sub(r"\W+", "", title.lower()), dict(strands=set(), sources=set(), queries=0, title=title,
        year=year, id=ident, venue=venue, cites=cites, abstract=re.sub(r"\s+", " ", abstract or "").strip()))
    r["strands"].add(strand); r["sources"].add(src); r["queries"] += 1
    if len(abstract or "") > len(r["abstract"]): r["abstract"] = re.sub(r"\s+", " ", abstract)
    if cites and not r["cites"]: r["cites"] = cites

NS = {"a": "http://www.w3.org/2005/Atom", "o": "http://a9.com/-/spec/opensearch/1.1/"}
for s, qs in ARXIV.items():
    for q in qs:
        b = get("https://export.arxiv.org/api/query?" + urllib.parse.urlencode(dict(search_query=q, max_results=40, sortBy="relevance")))
        time.sleep(3.2)
        if b is None: log.append((s, "arxiv", q, "FAILED", 0)); continue
        t = ET.fromstring(b); es = t.findall("a:entry", NS)
        log.append((s, "arxiv", q, t.findtext("o:totalResults", "?", NS), len(es)))
        for e in es:
            add(s, "arxiv", q, e.findtext("a:title", "", NS), e.findtext("a:published", "", NS)[:4],
                "arXiv:" + e.findtext("a:id", "", NS).split("/abs/")[-1], "arXiv", "", e.findtext("a:summary", "", NS))
for s, qs in OPENALEX.items():
    for q in qs:
        b = get("https://api.openalex.org/works?" + urllib.parse.urlencode({"search": q, "per-page": 40, "filter": "from_publication_date:2019-01-01"}))
        if b is None: log.append((s, "openalex", q, "FAILED", 0)); continue
        j = json.loads(b); log.append((s, "openalex", q, j["meta"]["count"], len(j["results"])))
        for w in j["results"]:
            inv = w.get("abstract_inverted_index") or {}
            ab = " ".join(x for _, x in sorted((p, k) for k, v in inv.items() for p in v))
            v = ((w.get("primary_location") or {}).get("source") or {}).get("display_name", "")
            add(s, "openalex", q, w.get("title"), str(w.get("publication_year")), w.get("doi") or w["id"], v, w.get("cited_by_count"), ab)
for s, qs in PUBMED.items():
    for q in qs:
        b = get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?" + urllib.parse.urlencode(dict(db="pubmed", term=q, retmode="json", retmax=40, sort="relevance")))
        if b is None: log.append((s, "pubmed", q, "FAILED", 0)); continue
        j = json.loads(b)["esearchresult"]; ids = j["idlist"]; log.append((s, "pubmed", q, j["count"], len(ids)))
        if not ids: continue
        time.sleep(0.5)
        x = get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?" + urllib.parse.urlencode(dict(db="pubmed", id=",".join(ids), retmode="xml")))
        time.sleep(0.5)
        if x is None: continue
        for a in ET.fromstring(x).iter("PubmedArticle"):
            T = lambda p: "".join(a.find(p).itertext()) if a.find(p) is not None else ""
            add(s, "pubmed", q, T(".//ArticleTitle").rstrip("."), T(".//PubDate/Year"), "PMID:" + T(".//PMID"), T(".//Journal/Title"), "",
                " ".join("".join(z.itertext()) for z in a.iter("AbstractText")))
with open("records.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow("strands sources queries title year id venue cites abstract".split())
    for r in sorted(rows.values(), key=lambda r: -r["queries"]):
        w.writerow(["".join(sorted(r["strands"])), "+".join(sorted(r["sources"])), r["queries"], r["title"], r["year"], r["id"], r["venue"], r["cites"], r["abstract"]])
with open("search_log.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["strand", "source", "query", "total_hits", "retrieved"]); w.writerows(log)
print("retrieved", sum(l[4] for l in log), "unique", len(rows))
