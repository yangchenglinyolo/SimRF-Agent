"""Query IEEE Xplore web search for curated paper candidates per topic.
Writes hub/papers/ieee_candidates.json
"""
import json, urllib.request, urllib.error, ssl

BASE = r"D:/Users/admin/Desktop/相控阵系统/RFDesignBench Evaluating Simulation-Grounded Language Agents for RF Engineering Design/hub/papers"
OUT = "ieee_candidates.json"

TOPICS = {
    "array":           ["phased array beamforming", "phased array antenna calibration"],
    "antena":          ["microstrip antenna array", "wideband antenna design measured simulated"],
    "filters":         ["microstrip bandpass filter measured simulated", "substrate integrated waveguide filter"],
    "couplers":        ["branch line coupler measured simulated", "directional coupler microstrip"],
    "phase-shifters":  ["microstrip phase shifter measured simulated", "reflective phase shifter"],
    "power-dividers":  ["Wilkinson power divider measured simulated", "Gysel power divider"],
}

URL = "https://ieeexplore.ieee.org/rest/search"
CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE

def search(q, n=15):
    body = json.dumps({"queryText": q, "pageNumber": 1, "pageSize": n,
                       "sortType": "relevance", "returnFacets": ["ALL"]}).encode()
    req = urllib.request.Request(URL, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Referer", "https://ieeexplore.ieee.org/")
    req.add_header("Accept", "application/json")
    req.add_header("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64)")
    with urllib.request.urlopen(req, timeout=40, context=CTX) as r:
        return json.loads(r.read().decode())

results = {}
seen = set()
for folder, queries in TOPICS.items():
    collected = []
    for q in queries:
        try:
            data = search(q)
        except Exception as e:
            print("ERR", folder, q, repr(e)[:80]); continue
        for rec in data.get("records", []):
            an = rec.get("articleNumber")
            if not an or an in seen:
                continue
            # only subscribed/IEL accessible
            at = (rec.get("accessType") or {}).get("type", "")
            if at not in ("subscribed", "open_access", "ieee_complimentary"):
                continue
            seen.add(an)
            authors = "; ".join((a.get("preferredName") or "") for a in rec.get("authors", [])[:4])
            collected.append({
                "arnumber": an,
                "title": rec.get("articleTitle", ""),
                "authors": authors,
                "venue": rec.get("publicationTitle", ""),
                "year": rec.get("publicationYear", ""),
                "doi": rec.get("doi", ""),
                "pdf": f"https://ieeexplore.ieee.org/stampPDF/getPDF.jsp?tp=&arnumber={an}",
                "article": f"https://ieeexplore.ieee.org/document/{an}/",
                "query": q,
            })
    results[folder] = collected
    print(f"{folder}: {len(collected)} candidates")

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("WROTE", OUT)
