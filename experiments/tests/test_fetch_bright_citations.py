import json
import urllib.parse

import pytest

from experiments.scripts import fetch_bright_citations as F

SECRET = "someone@example.org"
BRIGHT = {"id": "https://openalex.org/W1", "title": F.BRIGHT_TITLE, "publication_year": 2025,
          "doi": "https://doi.org/10.48550/arxiv.2407.12883", "type": "conference-paper", "cited_by_count": 3}


def _work(i, title, inv=None, doi=None, locations=None, year=2025):
    return {"id": f"https://openalex.org/W{i}", "title": title, "publication_year": year, "doi": doi,
            "abstract_inverted_index": inv, "locations": locations or [], "type": "article"}


class FakeAPI:
    """Answers by path + filter; records every URL it is asked for."""

    def __init__(self, citing_pages, search_results=(), fail_first=0):
        self.citing_pages, self.search_results, self.fail_first, self.urls = citing_pages, search_results, fail_first, []

    def __call__(self, url):
        self.urls.append(url)
        if self.fail_first > 0:
            self.fail_first -= 1
            return 429, "{}"
        u = urllib.parse.urlparse(url)
        q = dict(urllib.parse.parse_qsl(u.query))
        assert q.get("mailto") == SECRET  # the address is sent on every request
        if u.path.startswith("/works/doi:"):
            return 200, json.dumps(BRIGHT)
        if q["filter"].startswith("title.search:"):
            return 200, json.dumps({"results": list(self.search_results)})
        assert "cursor" not in q
        rec = q["filter"].split(":", 1)[1]
        pages = self.citing_pages[rec]
        i = int(q["page"]) - 1
        count = sum(len(p) for p in pages)
        return 200, json.dumps({"meta": {"count": count, "note": f"echo {SECRET}"},
                                "results": pages[i] if i < len(pages) else []})


def test_mailto_required_and_never_falls_back():
    with pytest.raises(SystemExit, match="OPENALEX_MAILTO is not set"):
        F.get_mailto({})
    with pytest.raises(SystemExit):
        F.get_mailto({"OPENALEX_MAILTO": "   ", "EMAIL": "x@y.z"})
    assert F.get_mailto({"OPENALEX_MAILTO": SECRET}) == SECRET


def test_client_strips_mailto_from_public_url_and_retries():
    api = FakeAPI({}, fail_first=2)
    c = F.Client(api, SECRET, sleep=lambda s: None)
    res, public = c.get(f"/works/doi:{F.BRIGHT_DOI}", {"select": "id"})
    assert res["id"] == BRIGHT["id"] and SECRET not in public and "mailto" not in public
    assert [e["status"] for e in c.log] == [429, 429, 200] and all(SECRET not in e["url"] for e in c.log)
    with pytest.raises(SystemExit, match="after 5 tries"):
        F.Client(FakeAPI({}, fail_first=9), SECRET, sleep=lambda s: None).get("/works", {"filter": "x"})


def _full(start, n=200):
    return [_work(start + k, f"t{start + k}") for k in range(n)]


def _pages_requested(api):
    return [int(dict(urllib.parse.parse_qsl(urllib.parse.urlparse(u).query))["page"])
            for u in api.urls if "cites" in u]


def test_numbered_pages_stop_on_short_page(monkeypatch):
    api = FakeAPI({"W1": [_full(0), _full(200), _full(400, 7)]})
    works, raw = F.fetch_citations(F.Client(api, SECRET, sleep=lambda s: None), "https://openalex.org/W1")
    assert _pages_requested(api) == [1, 2, 3] and len(works) == 407 and len(raw) == 3
    q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(api.urls[0]).query))
    assert q["per-page"] == "200" and q["filter"] == "cites:W1"


def test_numbered_pages_stop_when_reported_count_reached():
    # exactly 400 results: page 2 is full, but meta.count (400) is reached, so page 3 is never requested
    api = FakeAPI({"W1": [_full(0), _full(200)]})
    works, _ = F.fetch_citations(F.Client(api, SECRET, sleep=lambda s: None), "https://openalex.org/W1")
    assert _pages_requested(api) == [1, 2] and len(works) == 400


def test_numbered_pages_single_short_page_and_empty():
    api = FakeAPI({"W1": [[_work(1, "a")]]})
    F.fetch_citations(F.Client(api, SECRET, sleep=lambda s: None), "https://openalex.org/W1")
    assert _pages_requested(api) == [1]
    api = FakeAPI({"W1": [[]]})
    works, _ = F.fetch_citations(F.Client(api, SECRET, sleep=lambda s: None), "https://openalex.org/W1")
    assert works == [] and _pages_requested(api) == [1]


def test_numbered_pages_give_up_beyond_limit(monkeypatch):
    monkeypatch.setattr(F, "MAX_PAGES", 2)
    api = FakeAPI({"W1": [_full(0), _full(200), _full(400)] + [_full(600)]})
    api_count = lambda url: (lambda r: (r[0], json.dumps(dict(json.loads(r[1]), meta={"count": 10**6}))))(api(url))
    with pytest.raises(SystemExit, match="more than 2 pages"):
        F.fetch_citations(F.Client(api_count, SECRET, sleep=lambda s: None), "https://openalex.org/W1")


def test_find_records_adds_exact_title_matches_only():
    other = dict(BRIGHT, id="https://openalex.org/W2", title="BRIGHT: a realistic and challenging benchmark "
                 "for reasoning intensive retrieval")
    near = dict(BRIGHT, id="https://openalex.org/W3", title="BRIGHT benchmark analysis")
    c = F.Client(FakeAPI({}, search_results=[BRIGHT, other, near]), SECRET, sleep=lambda s: None)
    assert [r["id"][-2:] for r in F.find_records(c)] == ["W1", "W2"]


def test_rebuild_abstract_and_arxiv_id():
    assert F.rebuild_abstract({"world.": [1], "Hello": [0], "again": [2]}) == "Hello world. again"
    assert F.rebuild_abstract(None) is None and F.rebuild_abstract({}) is None
    assert F.arxiv_id({"doi": "https://doi.org/10.48550/arXiv.2501.01234"}) == "2501.01234"
    assert F.arxiv_id({"doi": None, "locations": [{"landing_page_url": "https://arxiv.org/abs/2502.00001v3"}]}) == "2502.00001"
    assert F.arxiv_id({"locations": [{"pdf_url": "http://arxiv.org/pdf/2503.12345v1.pdf"}]}) == "2503.12345"
    assert F.arxiv_id({"doi": "https://doi.org/10.1145/1", "locations": [{"landing_page_url": "https://acm.org/x"}]}) is None


def test_merge_deduplicates_and_records_sources():
    a, b = _work(5, "Shared paper", year=2025), _work(6, "Only in two", year=2024)
    papers = F.merge({"https://openalex.org/W1": [a], "https://openalex.org/W2": [a, b]})
    assert [p["id"] for p in papers] == ["W6", "W5"]  # sorted by year then title
    assert papers[1]["cites_bright_records"] == ["https://openalex.org/W1", "https://openalex.org/W2"]


@pytest.mark.parametrize("title, abstract, terms", [
    ("Learning to Rewrite", "We study query rewriting.", ["query rewriting"]),
    ("Sub-queries help", "x", ["sub-query"]),
    ("Subquery planning", "x", ["sub-query"]),
    ("A sub query view", "x", ["sub-query"]),
    ("Stack Overflow answers", "x", ["StackOverflow"]),
    ("Small Language Models for RAG", "Routers and oracles.", ["router", "oracle", "small language model"]),
    ("Rerouting traffic", "nothing relevant", []),
    ("LeetCode and code retrieval", "x", ["code retrieval", "LeetCode"]),
])
def test_mark_terms_and_variants(title, abstract, terms):
    marked, hits, no_abs = F.mark({"title": title, "abstract": abstract})
    assert sorted(hits) == sorted(terms) and marked == bool(terms) and not no_abs


def test_missing_abstract_is_always_marked():
    assert F.mark({"title": "Unrelated", "abstract": None}) == (True, [], True)


def test_end_to_end_never_saves_the_address(tmp_path):
    inv = {"We": [0], "use": [1], "query": [2], "expansion": [3]}
    pages = [[_work(10, "Paper A", inv, doi="https://doi.org/10.48550/arXiv.2501.00010"),
              _work(11, f"Paper B by {SECRET}", None)]]
    api = FakeAPI({"W1": pages})
    rc = F.main([], env={"OPENALEX_MAILTO": SECRET}, fetch=api, out=tmp_path, sleep=lambda s: None)
    assert rc == 0
    for f in tmp_path.rglob("*"):
        if f.is_file():
            assert SECRET not in f.read_text(encoding="utf-8"), f
    data = json.loads((tmp_path / "bright_citations.json").read_text())
    c = data["metadata"]["counts"]
    assert c["total_retrieved"] == 2 and c["with_abstract"] == 1 and c["marked"] == 2
    assert c["marked_by_term"] == 1 and c["marked_only_for_missing_abstract"] == 1
    assert "dated snapshot" in data["metadata"]["snapshot"].lower()
    assert (tmp_path / "shortlist.csv").read_text().splitlines()[0] == "id,year,title"
    assert (tmp_path / "bright_citations.csv").read_text().splitlines()[0] == \
        "id,year,title,missing_abstract,missing_arxiv_id"


def test_stops_for_confirmation_when_several_records(tmp_path):
    other = dict(BRIGHT, id="https://openalex.org/W2")
    api = FakeAPI({}, search_results=[other])
    rc = F.main([], env={"OPENALEX_MAILTO": SECRET}, fetch=api, out=tmp_path, sleep=lambda s: None)
    assert rc == 2 and not any(tmp_path.iterdir())
    assert not any("cites:" in u for u in api.urls)  # nothing fetched


def test_stops_without_mailto(tmp_path):
    api = FakeAPI({})
    with pytest.raises(SystemExit, match="not set"):
        F.main([], env={}, fetch=api, out=tmp_path)
    assert api.urls == []


def test_error_message_keeps_body_without_the_address():
    body = json.dumps({"error": "Unauthorized", "message": f"key required for {SECRET} "
                       f"({urllib.parse.quote(SECRET)}, {urllib.parse.quote_plus(SECRET)})"})
    c = F.Client(lambda url: (401, body), SECRET, sleep=lambda s: None)
    with pytest.raises(SystemExit) as e:
        c.get("/works", {"filter": "cites:W1"})
    msg = str(e.value)
    assert "HTTP 401" in msg and "Unauthorized" in msg and "key required for [redacted]" in msg
    assert SECRET not in msg and urllib.parse.quote(SECRET) not in msg and "mailto" not in msg
    with pytest.raises(SystemExit) as e:  # same after exhausting retries
        F.Client(lambda url: (503, body), SECRET, sleep=lambda s: None).get("/works", {"filter": "x"})
    assert "Unauthorized" in str(e.value) and SECRET not in str(e.value)
