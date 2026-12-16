import json
import math

import numpy as np
import pytest

from experiments.src.bright_data import Query, load_config, load_corpus, load_label_sets
from experiments.src.evaluation import Ranker, build_qrels, evaluate, load_run, save_run

CONFIG = "experiments/configs/bright_data.yaml"
L2 = math.log2


# ---------- ranking ----------

def test_top_k_orders_by_score_and_removes_excluded():
    r = Ranker(["d0", "d1", "d2", "d3", "d4"])
    ranked = r.top_k(np.array([0.9, 0.5, 0.95, 0.1, 0.7]), excluded=["d2"], k=3)
    assert ranked == [("d0", 0.9), ("d4", 0.7), ("d1", 0.5)]


def test_excluded_removed_before_cut_keeps_k_results():
    r = Ranker(["a", "b", "c", "d"])
    # a and b are the two best but excluded, so the top 2 must be c then d.
    assert [d for d, _ in r.top_k(np.array([4.0, 3.0, 2.0, 1.0]), excluded=["a", "b"], k=2)] == ["c", "d"]


def test_ties_broken_by_doc_id_descending():
    r = Ranker(["a", "b", "c", "d"])
    assert [d for d, _ in r.top_k(np.array([1.0, 1.0, 1.0, 2.0]), k=4)] == ["d", "c", "b", "a"]


def test_ties_at_cutoff_use_same_rule():
    r = Ranker(["a", "b", "c", "x"])
    # x is clearly first; a, b, c tie for the one remaining slot -> c wins.
    assert r.top_k(np.array([1.0, 1.0, 1.0, 5.0]), k=2) == [("x", 5.0), ("c", 1.0)]


def test_tie_order_is_independent_of_corpus_order():
    s = np.array([1.0, 1.0, 1.0])
    assert Ranker(["a", "b", "c"]).top_k(s, k=3) == Ranker(["c", "a", "b"]).top_k(s, k=3)


def test_ranker_rejects_bad_input():
    r = Ranker(["a", "b"])
    with pytest.raises(KeyError):
        r.top_k(np.array([1.0, 2.0]), excluded=["zzz"])
    with pytest.raises(ValueError):
        r.top_k(np.array([1.0, np.nan]))
    with pytest.raises(ValueError):
        r.top_k(np.array([1.0]))
    with pytest.raises(ValueError):
        Ranker(["a", "a"])


# ---------- metrics (hand-computed) ----------

def _run(*ids):
    return [(d, float(len(ids) - i)) for i, d in enumerate(ids)]


def test_metrics_hand_computed():
    qrels = {
        "q1": {"a": 1, "b": 1},           # gold at ranks 2 and 4
        "q2": {"c": 1},                   # gold at rank 1
        "q3": {"d": 1},                   # gold not retrieved
        "q4": {"e": 1, "f": 1, "g": 1},   # 1 of 3 gold at rank 1
    }
    run = {
        "q1": _run("x", "a", "y", "b"),
        "q2": _run("c", "x"),
        "q3": _run("x", "y"),
        "q4": _run("e", "x"),
    }
    m = evaluate(run, qrels)
    pq = m["per_query"]

    # q1: DCG = 1/log2(3) + 1/log2(5); IDCG = 1/log2(2) + 1/log2(3)
    ndcg_q1 = (1 / L2(3) + 1 / L2(5)) / (1 + 1 / L2(3))
    assert pq["q1"]["nDCG@10"] == pytest.approx(ndcg_q1)  # 0.650921
    assert pq["q1"]["Recall@1"] == 0.0
    assert pq["q1"]["Recall@5"] == 1.0
    assert pq["q2"] == {"nDCG@10": 1.0, "Recall@1": 1.0, "Recall@5": 1.0, "Recall@10": 1.0,
                        "Recall@25": 1.0, "Recall@100": 1.0}
    assert all(v == 0.0 for v in pq["q3"].values())
    # q4: DCG = 1; IDCG = 1 + 1/log2(3) + 1/log2(4); recall = 1/3 at every k
    assert pq["q4"]["nDCG@10"] == pytest.approx(1 / (1 + 1 / L2(3) + 0.5))  # 0.469278
    assert pq["q4"]["Recall@1"] == pytest.approx(1 / 3)

    assert m["num_queries"] == 4
    assert m["mean"]["nDCG@10"] == pytest.approx((ndcg_q1 + 1 + 0 + 1 / (1 + 1 / L2(3) + 0.5)) / 4)
    assert m["mean"]["Recall@1"] == pytest.approx((0 + 1 + 0 + 1 / 3) / 4)
    assert m["mean"]["Recall@5"] == pytest.approx((1 + 1 + 0 + 1 / 3) / 4)


def test_rank_beyond_cutoffs():
    # Gold at rank 11 and 26: counts for Recall@25 / @100 only; nDCG@10 is 0.
    ids = [f"n{i:02d}" for i in range(30)]
    ids[10], ids[25] = "g1", "g2"
    m = evaluate({"q": _run(*ids)}, {"q": {"g1": 1, "g2": 1}})["per_query"]["q"]
    assert m["nDCG@10"] == 0.0
    assert m["Recall@10"] == 0.0
    assert m["Recall@25"] == 0.5
    assert m["Recall@100"] == 1.0


def test_evaluated_order_is_saved_order_even_with_equal_scores():
    # trec_eval alone would put "b" before "a" on a tie; we score the saved order.
    m = evaluate({"q": [("a", 1.0), ("b", 1.0)]}, {"q": {"a": 1}})
    assert m["per_query"]["q"]["Recall@1"] == 1.0


def test_tied_ranker_output_scored_like_trec_eval():
    r = Ranker(["a", "b", "c"])
    ranking = r.top_k(np.array([1.0, 1.0, 1.0]), k=3)  # c, b, a
    m = evaluate({"q": ranking}, {"q": {"a": 1}})["per_query"]["q"]
    assert m["Recall@1"] == 0.0
    assert m["nDCG@10"] == pytest.approx(1 / L2(4))  # gold at rank 3 -> 0.5


def test_empty_run_counts_as_zero_not_dropped():
    m = evaluate({"q1": [], "q2": _run("a")}, {"q1": {"a": 1}, "q2": {"a": 1}})
    assert m["num_queries"] == 2
    assert m["mean"]["nDCG@10"] == 0.5


def test_evaluate_rejects_missing_queries_leaks_and_duplicates():
    with pytest.raises(ValueError, match="mismatch"):
        evaluate({"q1": _run("a")}, {"q1": {"a": 1}, "q2": {"b": 1}})
    with pytest.raises(ValueError, match="excluded"):
        evaluate({"q1": _run("a", "z")}, {"q1": {"a": 1}}, excluded={"q1": ["z"]})
    with pytest.raises(ValueError, match="duplicate"):
        evaluate({"q1": [("a", 2.0), ("a", 1.0)]}, {"q1": {"a": 1}})


def test_build_qrels():
    qs = [Query("0", "q", ("a", "b"), ("x",), "N/A")]
    assert build_qrels(qs) == {"0": {"a": 1, "b": 1}}
    with pytest.raises(ValueError):
        build_qrels([Query("0", "q", ("a",), ("a",), "")])


# ---------- saving ----------

def test_save_and_load_run(tmp_path):
    runs = {"leetcode": {"10": _run("a", "b"), "2": _run("c")}, "stackoverflow": {"0": _run("d")}}
    out = save_run(tmp_path, {"name": "unit"}, runs, {"leetcode": {"main": {"mean": {}}}})
    data = json.loads((out / "run.json").read_text())
    assert data["config"] == {"name": "unit"}
    assert list(data["results"]["leetcode"]) == ["2", "10"]  # numeric query-id order
    assert data["results"]["leetcode"]["10"] == {"doc_ids": ["a", "b"], "scores": [2.0, 1.0]}
    assert data["metadata"]["evaluation"]["tie_break"].startswith("score desc, doc_id desc")
    assert load_run(out / "run.json") == runs
    assert json.loads((out / "metrics.json").read_text())["config"] == {"name": "unit"}


# ---------- real data: oracle ranking through the full pipeline ----------

@pytest.mark.data
@pytest.mark.parametrize("domain", ["leetcode", "stackoverflow"])
def test_oracle_on_real_labels(domain):
    cfg = load_config(CONFIG)
    corpus = load_corpus(cfg["dataset"], domain, cfg["revision"])
    ranker = Ranker(corpus.ids)
    for name, ls in load_label_sets(cfg, domain).items():
        queries = ls.queries
        run = {}
        for q in queries:
            scores = np.zeros(len(corpus))
            scores[[ranker.index[g] for g in q.gold_ids]] = 1.0
            run[q.id] = ranker.top_k(scores, q.excluded_ids)
            assert len(run[q.id]) == 100
        m = evaluate(run, build_qrels(queries), {q.id: q.excluded_ids for q in queries})
        assert m["num_queries"] == cfg["domains"][domain]["expected_queries"]
        assert m["mean"]["nDCG@10"] == pytest.approx(1.0), name
        for q in queries:  # Recall@100 is capped when a query has more than 100 gold ids
            assert m["per_query"][q.id]["Recall@100"] == pytest.approx(min(100, len(q.gold_ids)) / len(q.gold_ids))
