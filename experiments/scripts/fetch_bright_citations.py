"""Papers citing BRIGHT (arXiv 2407.12883) from OpenAlex: a dated snapshot, plus a marked shortlist.

Usage (from repo root, after `source ~/research/codeqa/env.sh`; OPENALEX_MAILTO must be set):
    python -m experiments.scripts.fetch_bright_citations                    # stops if >1 BRIGHT record
    python -m experiments.scripts.fetch_bright_citations --confirm-records  # after confirming the records

The polite-pool address is read only from OPENALEX_MAILTO and is never written to any file or log:
it is added to request URLs only, and every saved value is checked for it.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

API = "https://api.openalex.org"
BRIGHT_DOI = "10.48550/arXiv.2407.12883"
BRIGHT_TITLE = "BRIGHT: A Realistic and Challenging Benchmark for Reasoning-Intensive Retrieval"
SELECT = "id,doi,title,publication_year,abstract_inverted_index,ids,locations,type"
OUT = Path("experiments/results/related_work")
MAX_TRIES, PAUSE_S = 5, 0.2
PER_PAGE, MAX_PAGES = 200, 50  # numbered paging reaches the first 10,000 results without a key

# The author's terms; variants: sub-query/subquery/sub query (and plural), Stack Overflow, plurals.
# Leading word boundary only, so plurals match but e.g. "rerouting" does not match "routing".
TERMS = {
    "query rewriting": r"query rewriting", "query reformulation": r"query reformulations?",
    "query expansion": r"query expansions?", "decomposition": r"decompositions?",
    "sub-query": r"sub[- ]?quer(?:y|ies)", "routing": r"routing", "router": r"routers?",
    "oracle": r"oracles?", "adaptive retrieval": r"adaptive retrieval",
    "query performance prediction": r"query performance predictions?", "code retrieval": r"code retrieval",
    "LeetCode": r"leetcode", "StackOverflow": r"stack ?overflow", "small language model": r"small language models?",
}
TERM_RES = {t: re.compile(r"\b" + p, re.I) for t, p in TERMS.items()}

Fetch = Callable[[str], tuple[int, str]]


def get_mailto(env: dict) -> str:
    v = (env.get("OPENALEX_MAILTO") or "").strip()
    if not v:
        raise SystemExit("OPENALEX_MAILTO is not set; stopping (no other address is used)")
    return v


def urllib_fetch(url: str) -> tuple[int, str]:
    req = urllib.request.Request(url, headers={"User-Agent": "codeqa-research (urllib)"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def redact(obj, secret: str):
    if isinstance(obj, str):
        return obj.replace(secret, "[redacted]")
    if isinstance(obj, list):
        return [redact(x, secret) for x in obj]
    if isinstance(obj, dict):
        return {redact(k, secret): redact(v, secret) for k, v in obj.items()}
    return obj


class Client:
    def __init__(self, fetch: Fetch, mailto: str, sleep: Callable[[float], None] = time.sleep):
        self.fetch, self.mailto, self.sleep, self.log = fetch, mailto, sleep, []

    def get(self, path: str, params: dict) -> tuple[dict, str]:
        """(json, public url without the mailto parameter)."""
        public = f"{API}{path}?{urllib.parse.urlencode(params)}" if params else f"{API}{path}"
        url = f"{API}{path}?{urllib.parse.urlencode(params | {'mailto': self.mailto})}"
        for attempt in range(1, MAX_TRIES + 1):
            status, body = self.fetch(url)
            self.log.append({"url": public, "status": status, "attempt": attempt})
            if status == 200:
                self.sleep(PAUSE_S)
                return redact(json.loads(body), self.mailto), public
            if status == 429 or status >= 500:
                self.sleep(2 ** (attempt - 1))
                continue
            raise SystemExit(f"HTTP {status} for {public}; stopping\nresponse body: {self._body(body)}")
        raise SystemExit(f"HTTP {status} after {MAX_TRIES} tries for {public}; stopping\n"
                         f"response body: {self._body(body)}")

    def _body(self, body: str, limit: int = 4000) -> str:
        """Error body for the message, with the polite-pool address removed (also URL-encoded forms)."""
        for form in {self.mailto, urllib.parse.quote(self.mailto), urllib.parse.quote_plus(self.mailto)}:
            body = body.replace(form, "[redacted]")
        return body[:limit]


def normalise_title(t: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def record_summary(w: dict) -> dict:
    return {k: w.get(k) for k in ("id", "title", "publication_year", "doi", "type", "cited_by_count")}


def find_records(c: Client) -> list[dict]:
    """The DOI record plus every work whose normalised title equals BRIGHT's."""
    sel = "id,title,publication_year,doi,type,cited_by_count"
    first, _ = c.get(f"/works/doi:{BRIGHT_DOI}", {"select": sel})
    found = {first["id"]: record_summary(first)}
    query = re.sub(r"[^A-Za-z0-9 ]+", " ", BRIGHT_TITLE)
    res, _ = c.get("/works", {"filter": f"title.search:{query}", "select": sel, "per-page": 50})
    for w in res.get("results", []):
        if normalise_title(w.get("title")) == normalise_title(BRIGHT_TITLE):
            found.setdefault(w["id"], record_summary(w))
    return list(found.values())


def fetch_citations(c: Client, record_id: str) -> tuple[list[dict], list[dict]]:
    """Numbered pages (no API key needed up to 10,000 results): page=1, 2, ... at PER_PAGE, until a page
    returns fewer than PER_PAGE results or the count OpenAlex reports for the query (meta.count) is reached."""
    short = record_id.rsplit("/", 1)[-1]
    works, pages = [], []
    for page in range(1, MAX_PAGES + 1):
        res, public = c.get("/works", {"filter": f"cites:{short}", "select": SELECT, "per-page": PER_PAGE,
                                       "page": page})
        pages.append({"url": public, "response": res})
        results = res.get("results", [])
        works += results
        reported = (res.get("meta") or {}).get("count")
        if len(results) < PER_PAGE or (reported is not None and len(works) >= reported):
            return works, pages
    raise SystemExit(f"{short}: more than {MAX_PAGES} pages; numbered paging stops at 10,000 results")


def rebuild_abstract(inv: dict | None) -> str | None:
    if not inv:
        return None
    pos = {p: w for w, ps in inv.items() for p in ps}
    return " ".join(pos[i] for i in sorted(pos))


_ARXIV_DOI = re.compile(r"10\.48550/arxiv\.(.+)$", re.I)
_ARXIV_URL = re.compile(r"arxiv\.org/(?:abs|pdf)/([^?#\s]+?)(?:v\d+)?(?:\.pdf)?$", re.I)


def arxiv_id(w: dict) -> str | None:
    m = _ARXIV_DOI.search(w.get("doi") or "")
    if m:
        return m.group(1)
    for loc in w.get("locations") or []:
        for u in (loc.get("landing_page_url"), loc.get("pdf_url")):
            m = _ARXIV_URL.search(u or "")
            if m:
                return m.group(1)
    return None


def merge(per_record: dict[str, list[dict]]) -> list[dict]:
    papers = {}
    for rec, works in per_record.items():
        for w in works:
            p = papers.setdefault(w["id"], {
                "id": w["id"].rsplit("/", 1)[-1], "openalex_url": w["id"], "doi": w.get("doi"),
                "arxiv_id": arxiv_id(w), "title": w.get("title"), "year": w.get("publication_year"),
                "type": w.get("type"), "abstract": rebuild_abstract(w.get("abstract_inverted_index")),
                "cites_bright_records": []})
            if rec not in p["cites_bright_records"]:
                p["cites_bright_records"].append(rec)
    return sorted(papers.values(), key=lambda p: (p["year"] or 0, normalise_title(p["title"])))


def mark(p: dict) -> tuple[bool, list[str], bool]:
    """(marked, matched terms, marked because the abstract is missing)."""
    text = f"{p.get('title') or ''}\n{p.get('abstract') or ''}"
    hits = [t for t, r in TERM_RES.items() if r.search(text)]
    no_abs = not p.get("abstract")
    return bool(hits) or no_abs, hits, no_abs


def write_outputs(out: Path, records: list[dict], papers: list[dict], pages: dict[str, list[dict]],
                  log: list[dict], mailto: str, started: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    for p in papers:
        p["marked"], p["matched_terms"], p["marked_no_abstract"] = mark(p)
    raw_dir = out / "raw"
    manifest = []
    for rec, ps in pages.items():
        d = raw_dir / rec.rsplit("/", 1)[-1]
        d.mkdir(parents=True, exist_ok=True)
        for i, pg in enumerate(ps, 1):
            f = d / f"page_{i:03d}.json"
            f.write_text(json.dumps(redact(pg, mailto), ensure_ascii=False) + "\n", encoding="utf-8")
            manifest.append({"path": str(f), "bytes": f.stat().st_size,
                             "sha256": hashlib.sha256(f.read_bytes()).hexdigest()})
    counts = {"total_retrieved": len(papers), "with_abstract": sum(bool(p["abstract"]) for p in papers),
              "without_abstract": sum(not p["abstract"] for p in papers),
              "without_arxiv_id": sum(not p["arxiv_id"] for p in papers),
              "marked": sum(p["marked"] for p in papers),
              "marked_by_term": sum(bool(p["matched_terms"]) for p in papers),
              "marked_only_for_missing_abstract": sum(p["marked_no_abstract"] and not p["matched_terms"] for p in papers),
              "reported_cited_by_count": {r["id"]: r["cited_by_count"] for r in records},
              "reported_query_count": {r: (ps_[0]["response"].get("meta") or {}).get("count") for r, ps_ in pages.items()},
              "retrieved_per_record": {r: len(ps_) for r, ps_ in
                                       ((r, {w["id"] for pg in pages[r] for w in pg["response"].get("results", [])})
                                        for r in pages)}}
    from experiments.src.evaluation import run_metadata
    meta = {"snapshot": "Dated snapshot of OpenAlex citation data; a later run can return a different list.",
            "retrieved_utc_start": started, "retrieved_utc_end": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": API, "polite_pool": True, "paging": f"numbered pages, per-page={PER_PAGE}", "bright_records": records, "select": SELECT,
            "abstracts": "rebuilt from abstract_inverted_index (words joined by single spaces; original "
                         "spacing and some punctuation are not recoverable); missing abstracts are left null",
            "arxiv_id": "from a 10.48550/arXiv DOI, else an arxiv.org abs/pdf URL in locations; else null",
            "marking": {"terms": TERMS, "rule": "case-insensitive match in title or abstract, leading word "
                        "boundary; papers without an abstract are always marked; nothing is removed"},
            "counts": counts, "raw_pages": {"files": len(manifest), "total_bytes": sum(m["bytes"] for m in manifest)},
            "requests": log, "run": run_metadata()}
    meta = redact(meta, mailto)
    (out / "bright_citations.json").write_text(
        json.dumps({"metadata": meta, "papers": papers}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (out / "bright_citations.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "year", "title", "missing_abstract", "missing_arxiv_id"])
        for p in papers:
            w.writerow([p["id"], p["year"], p["title"], int(not p["abstract"]), int(not p["arxiv_id"])])
    with (out / "shortlist.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "year", "title"])
        for p in papers:
            if p["marked"]:
                w.writerow([p["id"], p["year"], p["title"]])
    (out / "raw_manifest.json").write_text(json.dumps({"files": manifest}, indent=2) + "\n", encoding="utf-8")
    leaks = [str(f) for f in out.rglob("*") if f.is_file() and mailto in f.read_text(encoding="utf-8", errors="replace")]
    if leaks:
        raise RuntimeError(f"polite-pool address found in saved files: {leaks}")
    return counts


def main(argv=None, env=None, fetch: Fetch = urllib_fetch, out: Path = OUT, sleep=time.sleep) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--confirm-records", action="store_true")
    a = p.parse_args(argv)
    mailto = get_mailto(os.environ if env is None else env)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    c = Client(fetch, mailto, sleep)
    records = find_records(c)
    print(json.dumps({"bright_records": records}, indent=2))
    if len(records) > 1 and not a.confirm_records:
        print(f"{len(records)} BRIGHT records found; stopping for confirmation (re-run with --confirm-records)")
        return 2
    per_record, pages = {}, {}
    for r in records:
        per_record[r["id"]], pages[r["id"]] = fetch_citations(c, r["id"])
    counts = write_outputs(out, records, merge(per_record), pages, c.log, mailto, started)
    print(json.dumps(counts, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
