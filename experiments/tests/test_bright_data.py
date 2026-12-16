from dataclasses import fields

import pytest
from huggingface_hub import try_to_load_from_cache

from experiments.src.bright_data import (
    Corpus,
    Query,
    clean_id_list,
    has_gold_answer,
    load_config,
    load_corpus,
    load_queries,
    to_query,
)
from experiments.scripts.download_bright import check_domain, duplicate_stats

CONFIG = "experiments/configs/bright_data.yaml"


def test_clean_id_list_drops_placeholder_and_casts():
    assert clean_id_list(["N/A"]) == ()
    assert clean_id_list(None) == ()
    assert clean_id_list(["a.txt", " ", 7]) == ("a.txt", "7")


def test_has_gold_answer():
    assert not has_gold_answer("N/A")
    assert not has_gold_answer("  ")
    assert not has_gold_answer(None)
    assert has_gold_answer("Use FLATTEN.")


def test_to_query_keeps_gold_answer_and_drops_reasoning():
    row = {"id": 0, "query": "q", "reasoning": "secret", "gold_ids": ["d1"],
           "gold_ids_long": ["N/A"], "excluded_ids": ["N/A"], "gold_answer": "ans"}
    q = to_query(row)
    assert q == Query(id="0", query="q", gold_ids=("d1",), excluded_ids=(), gold_answer="ans")
    assert "reasoning" not in {f.name for f in fields(Query)}


def test_duplicate_stats_counts_without_removing():
    corpus = Corpus(ids=["a", "b", "c", "d"], contents=["x", "x", "y", "x"])
    queries = [Query("0", "q", ("a",), ("d",), "N/A")]
    stats = duplicate_stats(corpus, queries)
    assert len(corpus) == 4
    assert stats["unique_contents"] == 2
    assert stats["duplicate_groups"] == 1
    assert stats["documents_in_duplicate_groups"] == 3
    assert stats["redundant_documents"] == 2
    assert stats["gold_pairs_with_unlabelled_exact_copy"] == 1  # "b" is unlabelled


def test_check_domain_flags_count_mismatch():
    corpus = Corpus(ids=["a"], contents=["x"])
    result = check_domain("t", {"expected_queries": 2, "expected_documents": 1},
                          [Query("0", "q", ("a",), (), "")], corpus)
    assert not result["passed"]
    assert not result["checks"]["query_count"]["passed"]
    assert result["checks"]["document_count"]["passed"]


def _cached(cfg: dict, domain: str) -> bool:
    return all(
        isinstance(try_to_load_from_cache(cfg["dataset"], f"{cfg_name}/{domain}-00000-of-00001.parquet",
                                          revision=cfg["revision"], repo_type="dataset"), str)
        for cfg_name in ("examples", "documents")
    )


@pytest.mark.data
@pytest.mark.parametrize("domain", ["leetcode", "stackoverflow"])
def test_real_counts(domain):
    cfg = load_config(CONFIG)
    if not _cached(cfg, domain):
        pytest.skip("BRIGHT not cached; run experiments.scripts.download_bright first")
    expected = cfg["domains"][domain]
    assert len(load_queries(cfg["dataset"], domain, cfg["revision"])) == expected["expected_queries"]
    assert len(load_corpus(cfg["dataset"], domain, cfg["revision"])) == expected["expected_documents"]


def test_revision_must_be_full_commit_sha():
    from experiments.src.bright_data import fetch_parquet

    with pytest.raises(ValueError, match="40-character"):
        fetch_parquet("xlangai/BRIGHT", "examples", "leetcode", "main")
    with pytest.raises(ValueError, match="40-character"):
        fetch_parquet("xlangai/BRIGHT", "examples", "leetcode", "8c3fa985")


OFFLINE_PROBE = """
import json
from experiments.src.bright_data import load_config, load_corpus, load_label_sets
cfg = load_config("experiments/configs/bright_data.yaml")
out = {}
for domain in ("leetcode", "stackoverflow"):
    sets = load_label_sets(cfg, domain)
    main = {q.id: set(q.gold_ids) for q in sets["main"].queries}
    out[domain] = {n: {"gold": ls.gold_ids_total, "resolved": ls.source["resolved_revision"],
                       "changed_vs_main": sum(set(q.gold_ids) != main[q.id] for q in ls.queries)}
                   for n, ls in sets.items()}
    out[domain]["corpus_resolved"] = load_corpus(cfg["dataset"], domain, cfg["revision"]).source["resolved_revision"]
print(json.dumps(out))
"""


@pytest.mark.data
def test_label_revisions_are_respected_offline():
    # Regression: datasets.load_dataset ignores `revision` when HF_HUB_OFFLINE=1.
    import json, os, subprocess, sys

    cfg = load_config(CONFIG)
    if not all(_cached(cfg, d) for d in ("leetcode", "stackoverflow")):
        pytest.skip("BRIGHT not cached")
    env = os.environ | {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
    res = subprocess.run([sys.executable, "-c", OFFLINE_PROBE], env=env, capture_output=True, text=True, check=True)
    out = json.loads(res.stdout.strip().splitlines()[-1])
    pre = cfg["extra_label_revisions"]["stackoverflow"]["pre_2026_11_07"]
    assert out["stackoverflow"]["main"] == {"gold": 569, "resolved": cfg["revision"], "changed_vs_main": 0}
    assert out["stackoverflow"]["pre_2026_11_07"] == {"gold": 478, "resolved": pre, "changed_vs_main": 13}
    assert out["leetcode"]["main"] == {"gold": 262, "resolved": cfg["revision"], "changed_vs_main": 0}
    assert out["leetcode"]["corpus_resolved"] == out["stackoverflow"]["corpus_resolved"] == cfg["revision"]


def test_gold_total_mismatch_raises(monkeypatch):
    import experiments.src.bright_data as bd

    q = Query("0", "q", ("a", "b"), (), "")
    monkeypatch.setattr(bd, "load_queries_with_source", lambda *a: ([q], {"resolved_revision": "x"}))
    cfg = {"dataset": "d", "revision": "r", "domains": {"t": {"expected_gold_ids": {"main": 3}}}}
    with pytest.raises(ValueError, match="2 gold ids loaded, expected 3"):
        bd.load_label_sets(cfg, "t")
    cfg["domains"]["t"]["expected_gold_ids"] = {"main": 2}
    assert bd.load_label_sets(cfg, "t")["main"].gold_ids_total == 2
