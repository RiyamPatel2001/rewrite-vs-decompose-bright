from fractions import Fraction

import pytest

from experiments.src.fusion import rrf


def _r(*ids):
    return [(d, float(len(ids) - i)) for i, d in enumerate(ids)]


def _filler(prefix, n):
    return [f"{prefix}{i:03d}" for i in range(n)]


def test_rrf_hand_computed():
    # x: 1/61; y: 1/62 + 1/61; z: 1/63; w: 1/62
    fused = rrf([_r("x", "y", "z"), _r("y", "w")], k=60)
    assert [d for d, _ in fused] == ["y", "x", "w", "z"]
    assert dict(fused) == pytest.approx({"y": 1 / 62 + 1 / 61, "x": 1 / 61, "w": 1 / 62, "z": 1 / 63})


def test_input_scores_are_ignored_only_ranks_matter():
    assert rrf([[("a", 100.0), ("b", -5.0)]]) == rrf([[("a", 0.2), ("b", 0.1)]])


def test_ties_broken_by_doc_id_descending():
    # a is rank 1 in list one only, b is rank 1 in list two only: exact tie -> b first.
    assert [d for d, _ in rrf([_r("a"), _r("b")])] == ["b", "a"]


def test_exact_ties_not_decided_by_float_rounding():
    # k=60: ranks (3, 80) and (24, 30) give the same fraction, but float sums differ:
    # 1/63 + 1/140 = 0.023015873015873014 < 1/84 + 1/90 = 0.023015873015873017.
    k = 60
    assert Fraction(1, k + 3) + Fraction(1, k + 80) == Fraction(1, k + 24) + Fraction(1, k + 30)
    assert 1 / (k + 3) + 1 / (k + 80) < 1 / (k + 24) + 1 / (k + 30)
    one, two = _filler("o", 100), _filler("t", 100)
    one[2], two[79] = "z", "z"   # z: ranks 3 and 80
    one[23], two[29] = "a", "a"  # a: ranks 24 and 30
    order = [d for d, _ in rrf([_r(*one), _r(*two)], k=k, top_k=200)]
    assert order.index("z") < order.index("a")  # exact tie -> doc_id desc; float would put a first


def test_top_k_cut_and_union():
    fused = rrf([_r(*"abcd"), _r(*"efgh")], k=60, top_k=3)
    assert [d for d, _ in fused] == ["e", "a", "f"]  # e/a tie at rank 1 -> e; f/b tie at rank 2 -> f


def test_rejects_duplicates_and_negative_k():
    with pytest.raises(ValueError):
        rrf([[("a", 1.0), ("a", 0.5)]])
    with pytest.raises(ValueError):
        rrf([_r("a")], k=-1)
