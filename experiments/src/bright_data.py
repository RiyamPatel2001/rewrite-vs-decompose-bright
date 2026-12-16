"""Load BRIGHT queries and corpora, one domain at a time.

Files are read straight from the HF hub snapshot of a pinned commit
(hf_hub_download), never through datasets.load_dataset: in offline mode
load_dataset silently ignores `revision` and returns whatever was cached last.
Every load verifies the commit it actually read and records the file's sha256.

The `reasoning` field is deliberately not loaded: it must never be used as
retrieval input. Query ids restart at "0" in every domain, so they are only
unique within a domain.
"""
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow.parquet as pq
import yaml
from huggingface_hub import hf_hub_download

PLACEHOLDER = "N/A"
COMMIT_SHA = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class Query:
    id: str
    query: str
    gold_ids: tuple[str, ...]
    excluded_ids: tuple[str, ...]
    gold_answer: str  # raw value; "N/A" in LeetCode


@dataclass(frozen=True)
class Corpus:
    ids: list[str]
    contents: list[str]
    source: dict | None = field(default=None, compare=False)

    def __len__(self) -> int:
        return len(self.ids)


@dataclass(frozen=True)
class LabelSet:
    name: str
    queries: list[Query]
    source: dict
    gold_ids_total: int


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def clean_id_list(values: list | None) -> tuple[str, ...]:
    """Cast ids to str and drop BRIGHT's ["N/A"] placeholder and empty entries."""
    return tuple(str(v) for v in values or [] if str(v).strip() not in ("", PLACEHOLDER))


def has_gold_answer(answer: str | None) -> bool:
    return (answer or "").strip() not in ("", PLACEHOLDER)


def to_query(row: dict) -> Query:
    return Query(
        id=str(row["id"]),
        query=row["query"],
        gold_ids=clean_id_list(row["gold_ids"]),
        excluded_ids=clean_id_list(row["excluded_ids"]),
        gold_answer=row["gold_answer"] or "",
    )


def fetch_parquet(dataset: str, config: str, domain: str, revision: str) -> tuple[Path, dict]:
    """Path to the parquet file at exactly `revision`, plus a record of what was read."""
    if not COMMIT_SHA.match(revision):
        raise ValueError(f"revision must be a full 40-character commit sha, got {revision!r}")
    filename = f"{config}/{domain}-00000-of-00001.parquet"
    path = Path(hf_hub_download(dataset, filename, repo_type="dataset", revision=revision))
    parts = path.parts
    resolved = parts[parts.index("snapshots") + 1] if "snapshots" in parts else None
    if resolved != revision:
        raise RuntimeError(f"{filename}: asked for {revision}, got snapshot {resolved}")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return path, {"dataset": dataset, "file": filename, "requested_revision": revision,
                  "resolved_revision": resolved, "file_sha256": h.hexdigest()}


def load_queries_with_source(dataset: str, domain: str, revision: str) -> tuple[list[Query], dict]:
    path, source = fetch_parquet(dataset, "examples", domain, revision)
    rows = pq.read_table(path, columns=["id", "query", "gold_ids", "excluded_ids", "gold_answer"]).to_pylist()
    return [to_query(r) for r in rows], source


def load_queries(dataset: str, domain: str, revision: str) -> list[Query]:
    return load_queries_with_source(dataset, domain, revision)[0]


def load_label_sets(cfg: dict, domain: str) -> dict[str, LabelSet]:
    """Label sets for a domain: "main" from cfg["revision"], plus any extra label revisions.

    Raises if an extra revision differs from main in anything other than gold_ids,
    or if any set's total gold-id count differs from expected_gold_ids in the config.
    """
    revisions = {"main": cfg["revision"], **cfg.get("extra_label_revisions", {}).get(domain, {})}
    expected = cfg["domains"][domain]["expected_gold_ids"]
    if set(expected) != set(revisions):
        raise ValueError(f"{domain}: expected_gold_ids covers {sorted(expected)}, label sets are {sorted(revisions)}")

    sets = {}
    for name, rev in revisions.items():
        queries, source = load_queries_with_source(cfg["dataset"], domain, rev)
        total = sum(len(q.gold_ids) for q in queries)
        if total != expected[name]:
            raise ValueError(f"{domain}/{name}@{rev[:8]}: {total} gold ids loaded, expected {expected[name]}")
        sets[name] = LabelSet(name, queries, source, total)

    strip = lambda ls: [(q.id, q.query, q.excluded_ids) for q in ls.queries]
    for name, ls in sets.items():
        if strip(ls) != strip(sets["main"]):
            raise ValueError(f"{domain}/{name}: query ids, text or excluded_ids differ from main")
    return sets


def load_corpus(dataset: str, domain: str, revision: str) -> Corpus:
    path, source = fetch_parquet(dataset, "documents", domain, revision)
    table = pq.read_table(path, columns=["id", "content"])
    return Corpus(ids=[str(i) for i in table.column("id").to_pylist()],
                  contents=table.column("content").to_pylist(), source=source)


def corpus_sha256(ids: list[str], contents: list[str]) -> str:
    """Hash of ids and contents in order (same scheme as the label-revision report)."""
    h = hashlib.sha256()
    for doc_id, content in zip(ids, contents):
        h.update(doc_id.encode("utf-8") + b"\0" + content.encode("utf-8") + b"\0")
    return h.hexdigest()
