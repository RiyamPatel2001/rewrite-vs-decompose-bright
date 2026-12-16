"""Download BRIGHT LeetCode and StackOverflow and verify them.

Usage (from repo root):
    python -m experiments.scripts.download_bright [--config experiments/configs/bright_data.yaml]

Writes a JSON report and exits non-zero if any check fails. Nothing is removed
or altered: duplicate documents are only counted.
"""
import argparse
import hashlib
import json
import platform
import sys
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from experiments.src.bright_data import Corpus, Query, has_gold_answer, load_config, load_corpus, load_queries


def duplicate_stats(corpus: Corpus, queries: list[Query]) -> dict:
    by_hash: dict[str, list[str]] = defaultdict(list)
    hash_of: dict[str, str] = {}
    for doc_id, content in zip(corpus.ids, corpus.contents):
        h = hashlib.sha256(content.encode("utf-8")).hexdigest()
        by_hash[h].append(doc_id)
        hash_of[doc_id] = h
    groups = [ids for ids in by_hash.values() if len(ids) > 1]

    # Gold docs that have a byte-identical copy which is neither gold nor excluded for that query.
    pairs, affected = 0, set()
    for q in queries:
        labelled = set(q.gold_ids) | set(q.excluded_ids)
        for g in q.gold_ids:
            if g in hash_of and any(c not in labelled for c in by_hash[hash_of[g]]):
                pairs += 1
                affected.add(q.id)

    return {
        "unique_contents": len(by_hash),
        "duplicate_groups": len(groups),
        "documents_in_duplicate_groups": sum(len(g) for g in groups),
        "redundant_documents": len(corpus) - len(by_hash),
        "largest_group_size": max((len(g) for g in groups), default=0),
        "gold_pairs_with_unlabelled_exact_copy": pairs,
        "queries_with_unlabelled_exact_copy_of_gold": len(affected),
    }


def check_domain(name: str, expected: dict, queries: list[Query], corpus: Corpus) -> dict:
    doc_ids = set(corpus.ids)
    all_gold = [g for q in queries for g in q.gold_ids]
    all_excl = [e for q in queries for e in q.excluded_ids]

    checks = {
        "query_count": {"expected": expected["expected_queries"], "observed": len(queries)},
        "document_count": {"expected": expected["expected_documents"], "observed": len(corpus)},
        "unique_query_ids": {"expected": len(queries), "observed": len({q.id for q in queries})},
        "unique_document_ids": {"expected": len(corpus), "observed": len(doc_ids)},
        "queries_without_gold": {"expected": 0, "observed": sum(1 for q in queries if not q.gold_ids)},
        "gold_ids_missing_from_corpus": {"expected": 0, "observed": sum(1 for g in all_gold if g not in doc_ids)},
        "excluded_ids_missing_from_corpus": {"expected": 0, "observed": sum(1 for e in all_excl if e not in doc_ids)},
        "gold_ids_also_excluded": {
            "expected": 0,
            "observed": sum(len(set(q.gold_ids) & set(q.excluded_ids)) for q in queries),
        },
    }
    for c in checks.values():
        c["passed"] = c["expected"] == c["observed"]

    info = {
        "gold_ids_total": len(all_gold),
        "gold_ids_per_query_mean": round(len(all_gold) / len(queries), 3) if queries else None,
        "queries_with_excluded_ids": sum(1 for q in queries if q.excluded_ids),
        "excluded_ids_total": len(all_excl),
        "queries_with_gold_answer": sum(1 for q in queries if has_gold_answer(q.gold_answer)),
        "duplicate_content": duplicate_stats(corpus, queries),
    }
    return {"passed": all(c["passed"] for c in checks.values()), "checks": checks, "info": info}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/configs/bright_data.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    domains = {}
    for name, expected in cfg["domains"].items():
        print(f"[{name}] loading queries and corpus ...", flush=True)
        queries = load_queries(cfg["dataset"], name, cfg["revision"])
        corpus = load_corpus(cfg["dataset"], name, cfg["revision"])
        domains[name] = check_domain(name, expected, queries, corpus)
        print(f"[{name}] {'PASS' if domains[name]['passed'] else 'FAIL'}", flush=True)

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_path": args.config,
        "config": cfg,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            **{pkg: version(pkg) for pkg in ("datasets", "huggingface-hub", "pyarrow")},
        },
        "passed": all(d["passed"] for d in domains.values()),
        "domains": domains,
    }
    out = Path(cfg["report_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({n: {"passed": d["passed"], **d["checks"], **d["info"]} for n, d in domains.items()}, indent=2))
    print(f"Report: {out}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
