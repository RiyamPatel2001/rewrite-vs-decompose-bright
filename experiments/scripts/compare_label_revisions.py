"""Compare each extra label revision against the main revision, per domain.

Usage (from repo root):
    python -m experiments.scripts.compare_label_revisions [--config experiments/configs/bright_data.yaml]

Checks that the corpus (ids, order, content), query ids, query text and
excluded_ids are identical, and reports gold ids per query for both revisions.
Writes experiments/results/data_check/<domain>_label_revisions.json; exits
non-zero if anything other than gold_ids differs.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from experiments.src.bright_data import load_config, load_corpus, load_queries


def corpus_digest(dataset: str, domain: str, revision: str) -> dict:
    corpus = load_corpus(dataset, domain, revision)
    h = hashlib.sha256()
    for doc_id, content in zip(corpus.ids, corpus.contents):
        h.update(doc_id.encode("utf-8") + b"\0" + content.encode("utf-8") + b"\0")
    return {"documents": len(corpus), "sha256_ids_and_content": h.hexdigest(), "ids": set(corpus.ids)}


def compare(dataset: str, domain: str, main_rev: str, name: str, other_rev: str) -> dict:
    main_c, other_c = corpus_digest(dataset, domain, main_rev), corpus_digest(dataset, domain, other_rev)
    main_q, other_q = load_queries(dataset, domain, main_rev), load_queries(dataset, domain, other_rev)
    by_id = {q.id: q for q in other_q}

    per_query, changed = {}, 0
    for q in main_q:
        o = by_id.get(q.id)
        old = set(o.gold_ids) if o else set()
        added, removed = sorted(set(q.gold_ids) - old), sorted(old - set(q.gold_ids))
        changed += bool(added or removed)
        per_query[q.id] = {"main": len(q.gold_ids), name: len(old), "added_in_main": added, "removed_in_main": removed}

    checks = {
        "corpus_identical": main_c["sha256_ids_and_content"] == other_c["sha256_ids_and_content"],
        "query_ids_identical": [q.id for q in main_q] == [q.id for q in other_q],
        "query_text_identical": all(by_id.get(q.id) and by_id[q.id].query == q.query for q in main_q),
        "excluded_ids_identical": all(by_id.get(q.id) and by_id[q.id].excluded_ids == q.excluded_ids for q in main_q),
        "gold_answer_identical": all(by_id.get(q.id) and by_id[q.id].gold_answer == q.gold_answer for q in main_q),
        "all_gold_ids_in_corpus": all(g in main_c["ids"] for qs in (main_q, other_q) for q in qs for g in q.gold_ids),
    }
    return {
        "revisions": {"main": main_rev, name: other_rev},
        "passed": all(checks.values()),
        "checks": checks,
        "corpus": {k: {"documents": c["documents"], "sha256_ids_and_content": c["sha256_ids_and_content"]}
                   for k, c in (("main", main_c), (name, other_c))},
        "summary": {
            "queries": len(main_q),
            "queries_with_changed_gold": changed,
            "gold_ids_total": {"main": sum(len(q.gold_ids) for q in main_q),
                               name: sum(len(q.gold_ids) for q in other_q)},
            "gold_ids_added_in_main": sum(len(v["added_in_main"]) for v in per_query.values()),
            "gold_ids_removed_in_main": sum(len(v["removed_in_main"]) for v in per_query.values()),
        },
        "gold_ids_per_query": per_query,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/configs/bright_data.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    ok = True
    for domain, revs in cfg.get("extra_label_revisions", {}).items():
        for name, rev in revs.items():
            report = compare(cfg["dataset"], domain, cfg["revision"], name, rev)
            out = Path(cfg["report_path"]).parent / f"{domain}_label_revisions.json"
            out.write_text(json.dumps({"config_path": args.config, **report}, indent=2) + "\n", encoding="utf-8")
            ok &= report["passed"]
            print(json.dumps({"domain": domain, "label_set": name, "passed": report["passed"],
                              "checks": report["checks"], "summary": report["summary"]}, indent=2))
            print(f"Report: {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
