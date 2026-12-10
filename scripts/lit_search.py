"""
lit_search.py - Documented literature search for MOD studies (manuscript section 2.1, Supplement S10).

Runs the free queries the manuscript reports, 2023-2026:
  Europe PMC (PubMed + open-access full text)
    EPMC-A  ("Mouth and Oral Diseases" OR "MOD dataset") AND (oral OR mouth) AND (classification OR "deep learning" OR CNN)
    EPMC-B  (kaggle) AND ("canker sores" OR "cold sores") AND ("oral lichen planus" OR "oral thrush")
            AND (classification OR "deep learning")
  OpenAlex (journals, conference proceedings, preprints; title, abstract and full text where indexed)
    OA-1  "mouth and oral diseases"
    OA-2  "MOD dataset" oral
    OA-3  "canker sores" "cold sores" "oral thrush" classification
    OA-4  "oral lichen planus" "gingivostomatitis" deep learning

Records are merged by DOI (else normalised title). Screening decisions are kept in a separate, hand-edited file,
results/paper/literature/decisions.csv (key, decision, reason), so a re-run keeps them; records without a decision are
marked "unscreened". Writes results/paper/literature/records.csv (one row per distinct record, with the queries that
found it, year, venue, DOI, decision, reason and the first 600 characters of the abstract) and search_log.md (date,
query strings, hit counts, flow counts).

Usage (repo root; no API keys):
    python scripts/lit_search.py
"""

import argparse
import csv
import datetime
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

UA = {"User-Agent": "lit-search/1.0 (research use)"}
YEARS = (2023, 2026)
EPMC = {
    "EPMC-A": '("Mouth and Oral Diseases" OR "MOD dataset") AND (oral OR mouth) AND (classification OR "deep learning" OR CNN)',
    "EPMC-B": '(kaggle) AND ("canker sores" OR "cold sores") AND ("oral lichen planus" OR "oral thrush") AND '
              '(classification OR "deep learning")',
}
OPENALEX = {
    "OA-1": '"mouth and oral diseases"',
    "OA-2": '"MOD dataset" oral',
    "OA-3": '"canker sores" "cold sores" "oral thrush" classification',
    "OA-4": '"oral lichen planus" "gingivostomatitis" deep learning',
}


def get(url, tries=4):
    for k in range(tries):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60))
        except Exception as e:  # noqa: BLE001
            print(f"[lit] retry {k + 1}: {e}", file=sys.stderr)
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"failed: {url}")


def norm_title(t):
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def key_of(doi, title):
    return ("doi:" + doi.lower().strip()) if doi else ("title:" + norm_title(title)[:120])


def epmc(name, q):
    out, cursor, hits = [], "*", None
    while True:
        url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(
            {"query": f"({q}) AND PUB_YEAR:[{YEARS[0]} TO {YEARS[1]}]", "format": "json", "pageSize": 100,
             "resultType": "core", "cursorMark": cursor})
        d = get(url)
        hits = d.get("hitCount", 0)
        for r in d.get("resultList", {}).get("result", []):
            out.append({"title": r.get("title", "").strip(), "year": r.get("pubYear", ""),
                        "venue": r.get("journalInfo", {}).get("journal", {}).get("title")
                        or r.get("bookOrReportDetails", {}).get("publisher", "") or r.get("source", ""),
                        "doi": (r.get("doi") or "").lower(), "abstract": re.sub(r"<[^>]+>", "", r.get("abstractText", "")),
                        "id": r.get("pmid") or r.get("id", "")})
        nxt = d.get("nextCursorMark")
        if not nxt or nxt == cursor or len(out) >= hits:
            break
        cursor = nxt
    return hits, out


def openalex_abstract(inv):
    if not inv:
        return ""
    pos = {}
    for w, ix in inv.items():
        for i in ix:
            pos[i] = w
    return " ".join(pos[i] for i in sorted(pos))


def openalex(name, q):
    out, cursor, hits = [], "*", None
    while cursor:
        url = "https://api.openalex.org/works?" + urllib.parse.urlencode(
            {"search": q, "filter": f"publication_year:{YEARS[0]}-{YEARS[1]}", "per-page": 200, "cursor": cursor})
        d = get(url)
        hits = d["meta"]["count"]
        for w in d["results"]:
            doi = (w.get("doi") or "").replace("https://doi.org/", "").lower()
            src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name", "")
            out.append({"title": (w.get("title") or "").strip(), "year": w.get("publication_year", ""), "venue": src or "",
                        "doi": doi, "abstract": openalex_abstract(w.get("abstract_inverted_index")),
                        "id": w.get("id", "").replace("https://openalex.org/", "")})
        cursor = d["meta"].get("next_cursor")
        if not d["results"]:
            break
        time.sleep(0.2)
    return hits, out


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--out", default=os.path.join("results", "paper", "literature"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    today = datetime.date.today().isoformat()

    records, counts = {}, {}
    for src, qs, fn in (("Europe PMC", EPMC, epmc), ("OpenAlex", OPENALEX, openalex)):
        for name, q in qs.items():
            hits, rows = fn(name, q)
            counts[name] = (src, q, hits, len(rows))
            print(f"[lit] {name}: {hits} hits, {len(rows)} fetched")
            for r in rows:
                k = key_of(r["doi"], r["title"])
                if k not in records and r["doi"] == "":
                    # a DOI-less record may match a DOI'd one by title
                    for k2, v in records.items():
                        if norm_title(v["title"]) == norm_title(r["title"]):
                            k = k2
                            break
                rec = records.setdefault(k, dict(r, key=k, queries=[]))
                if name not in rec["queries"]:
                    rec["queries"].append(name)
                for f in ("doi", "abstract", "venue", "year"):
                    if not rec.get(f) and r.get(f):
                        rec[f] = r[f]

    dec_path = os.path.join(args.out, "decisions.csv")
    decisions = {}
    if os.path.exists(dec_path):
        with open(dec_path, newline="", encoding="utf-8") as f:
            decisions = {r["key"]: r for r in csv.DictReader(f)}

    rows = sorted(records.values(), key=lambda r: (str(r["year"]), r["title"].lower()))
    with open(os.path.join(args.out, "records.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["key", "queries", "year", "title", "venue", "doi", "decision", "reason", "abstract_start"])
        for r in rows:
            d = decisions.get(r["key"], {})
            w.writerow([r["key"], ";".join(r["queries"]), r["year"], r["title"], r["venue"], r["doi"],
                        d.get("decision", "unscreened"), d.get("reason", ""), (r["abstract"] or "")[:600]])

    by_dec = {}
    for r in rows:
        dd = decisions.get(r["key"], {})
        by_dec.setdefault(dd.get("decision", "unscreened"), []).append(dd.get("reason", ""))
    epmc_keys = {r["key"] for r in rows if any(q.startswith("EPMC") for q in r["queries"])}
    oa_keys = {r["key"] for r in rows if any(q.startswith("OA") for q in r["queries"])}

    L = [f"# Literature search log ({today})", "",
         f"Publication years {YEARS[0]}-{YEARS[1]}. Generated by `scripts/lit_search.py`; screening decisions in "
         "`decisions.csv`, all records in `records.csv`.", "",
         "| Query | Source | Search string | Hits | Fetched |", "|---|---|---|---|---|"]
    for name, (src, q, hits, n) in counts.items():
        L.append(f"| {name} | {src} | `{q}` | {hits} | {n} |")
    L += ["", f"Distinct records: {len(rows)} (Europe PMC {len(epmc_keys)}, OpenAlex {len(oa_keys)}, both "
          f"{len(epmc_keys & oa_keys)}; Europe PMC records not in OpenAlex: {len(epmc_keys - oa_keys)}).", "",
          "| Decision | Records |", "|---|---|"]
    for dname in sorted(by_dec):
        L.append(f"| {dname} | {len(by_dec[dname])} |")
    ex = {}
    for r in rows:
        dd = decisions.get(r["key"], {})
        if dd.get("decision") == "excluded":
            ex[dd.get("reason", "")] = ex.get(dd.get("reason", ""), 0) + 1
    if ex:
        L += ["", "| Exclusion reason | Records |", "|---|---|"]
        for reason, n in sorted(ex.items(), key=lambda x: -x[1]):
            L.append(f"| {reason} | {n} |")
    with open(os.path.join(args.out, "search_log.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[lit] {len(rows)} distinct records; wrote {args.out}/records.csv and search_log.md")


if __name__ == "__main__":
    main()
