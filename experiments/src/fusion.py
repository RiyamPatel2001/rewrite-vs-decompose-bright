"""Reciprocal rank fusion (Cormack et al., 2009) of saved top-k rankings.

RRF(d) = sum over input rankings r of 1 / (k + rank_r(d)), rank 1-based. A
document absent from a ranking gets nothing from it; since inputs are saved
top-100 lists, a document ranked 101+ by one retriever loses that term.

Scores are summed as exact fractions, because RRF produces many exact ties
(e.g. rank 5 in one list only vs rank 5 in the other only) and float rounding
must not decide them. Ties go to the project-wide rule: score desc, doc_id desc.
"""
from collections.abc import Sequence
from fractions import Fraction

from experiments.src.evaluation import Ranking


def rrf(rankings: Sequence[Ranking], k: int = 60, top_k: int = 100) -> Ranking:
    if k < 0:
        raise ValueError("k must be non-negative")
    fused: dict[str, Fraction] = {}
    for ranking in rankings:
        ids = [d for d, _ in ranking]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate doc ids in an input ranking")
        for rank, d in enumerate(ids, start=1):
            fused[d] = fused.get(d, Fraction(0)) + Fraction(1, k + rank)
    ranked = sorted(fused.items(), key=lambda x: (x[1], x[0]), reverse=True)[:top_k]
    return [(d, float(s)) for d, s in ranked]
