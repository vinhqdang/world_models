"""Second round: targeted queries for the candidate gaps. Appends to records2.csv."""
import csv,json,re,time,urllib.parse,urllib.request,xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
AX=['abs:"digital twin" AND abs:"N-of-1"','abs:"digital twin" AND abs:crossover','abs:"digital twin" AND abs:"individual treatment"','abs:"digital twin" AND abs:"noise ceiling"',
'abs:"digital twin" AND abs:personalization AND abs:"population model"','abs:"noise ceiling" AND abs:"treatment"','abs:"world model" AND abs:repeatability','abs:"world model" AND abs:"paired" AND abs:"real robot"',
'abs:"individual treatment effect" AND abs:"replicate"','abs:"prediction-powered" AND abs:robot','abs:"prediction-powered" AND abs:"digital twin"','abs:"counterfactual" AND abs:"second moment"']
OA=["validating digital twin individual treatment response crossover trial real patients","repeatability ceiling individual treatment effect prediction replicate crossover","variance components treatment by patient interaction individual response prediction upper bound accuracy",
"digital twin personalised prediction versus population average benefit of personalization","digital twin postprandial glucose repeated meals individual prediction validation","simulated policy evaluation paired real robot trials statistical inference control variates",
"evaluating counterfactual predictions using repeated measurements same patient different treatments","reproducibility of postprandial glucose responses duplicate meals continuous glucose monitoring"]
UA={"User-Agent":"litsearch/1.0"}; N={"a":"http://www.w3.org/2005/Atom","o":"http://a9.com/-/spec/opensearch/1.1/"}
get=lambda u:urllib.request.urlopen(urllib.request.Request(u,headers=UA),timeout=50).read()
def oa(q):
    try: j=json.loads(get("https://api.openalex.org/works?"+urllib.parse.urlencode({"search":q,"per-page":20,"filter":"from_publication_date:2015-01-01"})))
    except Exception as e: return q,"FAILED",[]
    o=[]
    for w in j["results"]:
        ab=" ".join(x for _,x in sorted((p,k) for k,v in (w.get("abstract_inverted_index") or {}).items() for p in v))
        o.append((q,w.get("title") or "",w.get("publication_year"),w.get("doi") or w["id"],w.get("cited_by_count"),ab))
    return q,j["meta"]["count"],o
rows,log=[],[]
with ThreadPoolExecutor(3) as ex:
    fut=[ex.submit(oa,q) for q in OA]
    for q in AX:
        for k in range(3):
            try: t=ET.fromstring(get("https://export.arxiv.org/api/query?"+urllib.parse.urlencode(dict(search_query=q,max_results=20)))); break
            except Exception: t=None; time.sleep(5)
        time.sleep(3)
        if t is None: log.append(("arxiv",q,"FAILED",0)); continue
        es=t.findall("a:entry",N); log.append(("arxiv",q,t.findtext("o:totalResults","?",N),len(es)))
        for e in es: rows.append((q,re.sub(r"\s+"," ",e.findtext("a:title","",N)),e.findtext("a:published","",N)[:4],"arXiv:"+e.findtext("a:id","",N).split("/abs/")[-1],"",re.sub(r"\s+"," ",e.findtext("a:summary","",N))))
    for f in fut:
        q,c,o=f.result(); log.append(("openalex",q,c,len(o))); rows+=o
seen=set(); w=csv.writer(open("records2.csv","w",newline="")); w.writerow("query title year id cites abstract".split())
for r in rows:
    k=re.sub(r"\W+","",r[1].lower())
    if k and k not in seen: seen.add(k); w.writerow(r); print(r[2],r[3][-28:],"|",r[1][:120])
w=csv.writer(open("search_log2.csv","w",newline="")); w.writerow("source query total_hits retrieved".split()); w.writerows(log); print(log)
