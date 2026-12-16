import re

import numpy as np
import pytest

from experiments.src.analysis import (bootstrap_indices, cv_router, headroom, headroom_report, oracle_gain,
                                      paired_diff, router_labels, router_report, score_gap, top10_overlap)
from experiments.src.bright_data import load_config
from experiments.src.evaluation import Ranker
from experiments.src.fusion import rrf
from experiments.src.llm_retrieval import TextRetriever, nonum_queries, remove_numbers

CFG = load_config("experiments/configs/llm_retrieval.yaml")
PAT = re.compile(CFG["exploratory_nonum"]["pattern"])


# ---------- number removal (clarification 9) ----------

def test_pattern_is_the_declared_one():
    assert CFG["exploratory_nonum"]["pattern"] in open("experiments/protocol.md", encoding="utf-8").read()


@pytest.mark.parametrize("text,expected", [
    ("two pointers LeetCode 846 hand of straights", "two pointers hand of straights"),
    ("leetcode problem #12 roman", "roman"),
    ("LeetCode#5   palindrome", "palindrome"),
    ("Leetcode Problem 1: two sum", ": two sum"),
    ("It is LeetCode 846? No. It is LeetCode 846? No.", "It is ? No. It is ? No."),
    ("LeetCode style problem", "LeetCode style problem"),   # no number: not covered
])
def test_remove_numbers(text, expected):
    assert remove_numbers(text, PAT) == expected


def test_texts_without_match_are_unchanged_byte_for_byte():
    t = "keep   these\nspaces"
    assert remove_numbers(t, PAT) == t


def test_nonum_drops_empty_subqueries_and_falls_back():
    assert nonum_queries(["LeetCode 12", "heap merge"], "orig", PAT) == (
        ["heap merge"], {"changed": 1, "dropped": 1, "fell_back_to_original": False})
    out, info = nonum_queries(["LeetCode 12", "leetcode #3"], "solve LeetCode 7 fast", PAT)
    assert out == ["solve fast"] and info["fell_back_to_original"]


# ---------- retrieval and two-level fusion (clarification 8) ----------

DOCS = ["a", "b", "c", "d", "e"]
BM25 = {"t1": [5, 4, 3, 2, 1], "t2": [1, 2, 3, 4, 5], "t3": [0, 0, 9, 0, 1]}
SBERT = {"t1": [.1, .9, .5, .3, .2], "t2": [.9, .1, .2, .3, .4], "t3": [.5, .4, .3, .2, .1]}


def make_retr(excluded=None, top_k=4):
    return TextRetriever(Ranker(DOCS), lambda t: np.array(BM25[t], float),
                         lambda ts: np.array([SBERT[t] for t in ts]), excluded or {"q": ()}, k=60, top_k=top_k)


def test_single_text_lists_and_fused():
    r = make_retr()
    r.prefetch([("q", "t1")])
    lists = r.method("q", ["t1"], multi=False)
    assert [d for d, _ in lists["bm25"]] == ["a", "b", "c", "d"]
    assert [d for d, _ in lists["sbert"]] == ["b", "c", "d", "e"]
    assert lists["fused"] == rrf([lists["bm25"], lists["sbert"]], k=60, top_k=4)
    # b: 1/62 + 1/61; c: 1/63 + 1/62; d: 1/64 + 1/63; a: 1/61
    assert [d for d, _ in lists["fused"]] == ["b", "c", "d", "a"]


def test_multi_is_two_level():
    r = make_retr()
    r.prefetch([("q", "t1"), ("q", "t2"), ("q", "t3")])
    out = r.method("q", ["t1", "t2", "t3"], multi=True)
    per = [r.lists("q", t) for t in ("t1", "t2", "t3")]
    assert out["fused"] == rrf([p["fused"] for p in per], k=60, top_k=4)
    assert out["bm25"] == rrf([p["bm25"] for p in per], k=60, top_k=4)
    flat = rrf([p[x] for p in per for x in ("bm25", "sbert")], k=60, top_k=4)
    assert out["fused"] != flat  # differs from flat fusion on this example


def test_multi_with_one_subquery_keeps_order():
    r = make_retr()
    r.prefetch([("q", "t1")])
    single = r.lists("q", "t1")
    one = r.method("q", ["t1"], multi=True)
    assert [d for d, _ in one["fused"]] == [d for d, _ in single["fused"]]


def test_excluded_removed_everywhere():
    r = make_retr({"q": ("b",)})
    r.prefetch([("q", "t1"), ("q", "t2")])
    out = r.method("q", ["t1", "t2"], multi=True)
    assert all("b" not in [d for d, _ in out[x]] for x in out)


def test_method_rejects_wrong_text_counts():
    r = make_retr()
    r.prefetch([("q", "t1"), ("q", "t2")])
    with pytest.raises(ValueError):
        r.method("q", ["t1", "t2"], multi=False)
    with pytest.raises(ValueError):
        r.method("q", [], multi=True)


# ---------- headroom formula and bootstrap (clarification 4) ----------

R5 = np.array([1.0, 0.0, 0.5])
R6 = np.array([0.0, 1.0, 0.5])
R5B = np.array([1.0, 0.0, 0.4])


def test_headroom_hand_computed():
    h = headroom(R5, R6, R5B)
    assert h["routing_gain"] == pytest.approx(2.5 / 3 - 0.5)       # mean(1,1,.5) - max(.5, .5)
    assert h["noise_gain"] == pytest.approx(0.5 - 0.5)              # mean(1,0,.5) - max(.5, .4667)
    assert h["headroom"] == pytest.approx(1 / 3)


def test_bootstrap_recomputes_better_fixed_per_resample():
    idx = np.array([[0, 0, 0], [1, 1, 1], [0, 1, 2]])
    h = headroom(R5, R6, R5B, idx)
    # row 0: r5 always better -> routing gain 0; row 1: r6 always better -> 0; row 2: full sample
    np.testing.assert_allclose(h["routing_gain"], [0.0, 0.0, 2.5 / 3 - 0.5])
    np.testing.assert_allclose(oracle_gain(R5, R6, idx), h["routing_gain"])


def test_bootstrap_indices_seeded_and_report_shape():
    a, b = bootstrap_indices(5, 100, 0), bootstrap_indices(5, 100, 0)
    np.testing.assert_array_equal(a, b)
    rep = headroom_report(R5, R6, R5B, bootstrap_indices(3, 200, 0))
    assert set(rep) == {"routing_gain", "noise_gain", "headroom"}
    assert rep["headroom"]["ci_low"] <= rep["headroom"]["estimate"] <= rep["headroom"]["ci_high"]


def test_paired_diff():
    d = paired_diff(np.array([1.0, 0.5]), np.array([0.5, 0.5]), np.array([[0, 0], [1, 1]]))
    # resample means are 0.5 and 0.0; numpy's linear percentile gives 0.0125 and 0.4875
    assert d["estimate"] == pytest.approx(0.25)
    assert (d["ci_low"], d["ci_high"]) == (pytest.approx(0.0125), pytest.approx(0.4875))


# ---------- router features and model ----------

def test_score_gap():
    s = [10.0, 9, 8, 7, 6, 5, 5, 5, 5, 4] + [1.0] * 90
    assert score_gap(s) == (pytest.approx(0.6), False)
    assert score_gap([0.0] * 100) == (0.0, True)
    assert score_gap([-0.2] + [-0.3] * 99) == (0.0, True)


def test_top10_overlap_uses_first_ten_only():
    a = [f"d{i}" for i in range(20)]
    b = [f"d{i}" for i in range(5, 25)]
    assert top10_overlap(a, b) == 0.5


def test_router_labels_ties_have_no_weight():
    y, w = router_labels(np.array([0.5, 0.2, 0.3]), np.array([0.5, 0.6, 0.1]))
    assert y.tolist() == [0, 1, 0] and w == pytest.approx([0.0, 0.4, 0.2])


def test_single_class_fold_counts_only_weighted_rows():
    X = np.arange(10, dtype=float).reshape(-1, 1)
    y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    w = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0], float)  # all R5 labels are ties
    pred, info = cv_router(X, y, w, folds=5, seed=0)
    assert pred.tolist() == [1] * 10 and len(info["single_class_folds"]) == 5


def test_scaler_fit_on_training_fold_only(monkeypatch):
    import sklearn.preprocessing

    sizes = []
    real_fit = sklearn.preprocessing.StandardScaler.fit

    def spy(self, X, *a, **k):
        sizes.append(len(X))
        return real_fit(self, X, *a, **k)

    monkeypatch.setattr(sklearn.preprocessing.StandardScaler, "fit", spy)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 2))
    y = (X[:, 0] > 0).astype(int)
    pred, info = cv_router(X, y, np.ones(20), folds=5, seed=0)
    assert sizes == [16] * 5 and not info["single_class_folds"]


def test_router_report_shares_uncapped_and_conditional():
    idx = bootstrap_indices(3, 500, 0)
    rep = router_report(np.array([0, 1, 0]), R5, R6, R5B, idx)  # perfect router on rows 0, 1
    assert rep["mean"]["routed"] == pytest.approx(2.5 / 3)
    gain, routing = rep["gain_over_better_fixed"]["estimate"], rep["headroom"]["routing_gain"]["estimate"]
    assert rep["share_of_uncorrected_oracle_gap"] == pytest.approx(gain / routing)
    if rep["headroom"]["headroom"]["ci_low"] > 0:
        assert rep["share_of_headroom_captured"] == pytest.approx(gain / rep["headroom"]["headroom"]["estimate"])
    else:
        assert rep["share_of_headroom_captured"] is None
    worse = router_report(np.array([1, 0, 0]), R5, R6, R5B, idx)  # always the wrong choice
    assert worse["share_of_uncorrected_oracle_gap"] < 0  # not capped
