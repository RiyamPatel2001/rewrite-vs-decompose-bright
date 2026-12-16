import math
import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(not os.environ.get("JAVA_HOME"), reason="needs Java 21 (source env.sh)")

K1, B = 0.9, 0.4


@pytest.fixture(scope="module")
def bm25():
    from experiments.src.bm25 import BrightBM25

    m = BrightBM25(k1=K1, b=B)
    # Words the analyzer keeps unchanged, so the hand computation works on the raw words.
    m.build(["cat dog", "cat cat fish", "bird"])
    return m


def test_analyzer_stems_and_drops_stopwords(bm25):
    assert bm25.tokenize("The Running dogs are jumping over THE lazy foxes") == \
        ["run", "dog", "jump", "over", "lazi", "fox"]
    assert bm25.tokenize("cat cat fish") == ["cat", "cat", "fish"]


def idf(df, n=3):
    return math.log(n + 1.0) - math.log(df + 0.5)  # gensim LuceneBM25Model


def w(tf, length, avgdl=2.0):
    return tf / (tf + K1 * (1 - B + B * length / avgdl))


def test_scores_match_hand_computation(bm25):
    # N=3, avgdl=6/3=2. Query "cat fish" has length 2 and is weighted like a document.
    q_cat, q_fish = idf(2) * w(1, 2), idf(1) * w(1, 2)
    d0 = q_cat * idf(2) * w(1, 2)                                   # "cat dog"
    d1 = q_cat * idf(2) * w(2, 3) + q_fish * idf(1) * w(1, 3)       # "cat cat fish"
    s = bm25.scores("cat fish")
    assert s.tolist() == pytest.approx([d0, d1, 0.0], rel=1e-6)
    # Spelled out: d0 = ln(1.6)^2 / 1.9^2 = 0.061196
    assert d0 == pytest.approx(math.log(1.6) ** 2 / 1.9**2)


def test_out_of_vocabulary_terms_do_not_count_toward_query_length(bm25):
    # doc2bow drops "zebra" before BM25 weighting, so the query length stays 1.
    np.testing.assert_array_equal(bm25.scores("cat zebra"), bm25.scores("cat"))


def test_no_known_terms_gives_all_zero(bm25):
    assert not bm25.scores("zebra").any()


def test_excluded_never_returned(bm25):
    from experiments.src.evaluation import Ranker

    ranked = Ranker(["d0", "d1", "d2"]).top_k(bm25.scores("cat fish"), excluded=["d1"], k=2)
    assert [d for d, _ in ranked] == ["d0", "d2"]
