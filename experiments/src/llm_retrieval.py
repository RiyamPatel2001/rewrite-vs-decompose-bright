"""Retrieval for generated query texts: BM25, SBERT and their RRF, per query text.

Single-text methods (R4, R5, R5b): bm25 / sbert lists as retrieved, fused = RRF of
the two. Multi-text methods (R6, R7, clarification 8): each sub-query is
retrieved and fused on its own, then the sub-query lists are combined with RRF;
bm25-only and sbert-only combine the sub-query bm25 / sbert lists the same way.
Excluded ids are removed before every top-k cut (by Ranker.top_k).
"""
import re
from collections.abc import Callable, Sequence

import numpy as np

from experiments.src.evaluation import Ranker, Ranking
from experiments.src.fusion import rrf

RETRIEVERS = ("bm25", "sbert", "fused")


def remove_numbers(text: str, pattern: re.Pattern) -> str:
    """Clarification 9: remove matches, then collapse whitespace. Texts without a match are returned unchanged."""
    if not pattern.search(text):
        return text
    return " ".join(pattern.sub(" ", text).split())


def nonum_queries(queries: Sequence[str], original: str, pattern: re.Pattern) -> tuple[list[str], dict]:
    """Apply removal to each (sub-)query; drop ones that become empty; if none are left, use the
    original query with the same removal applied."""
    out = [remove_numbers(q, pattern) for q in queries]
    info = {"changed": sum(a != b for a, b in zip(queries, out)), "dropped": sum(not q for q in out)}
    out = [q for q in out if q]
    info["fell_back_to_original"] = not out
    if not out:
        out = [remove_numbers(original, pattern)]
        if not out[0]:
            raise ValueError("original query is empty after number removal")
    return out, info


class TextRetriever:
    """Top-k lists for (query id, text) pairs, cached so each pair is retrieved once.

    bm25_scores(text) -> score vector over the corpus.
    sbert_scores(texts) -> matrix (len(texts), corpus size); called once per batch of new texts.
    """

    def __init__(self, ranker: Ranker, bm25_scores: Callable[[str], np.ndarray],
                 sbert_scores: Callable[[list[str]], np.ndarray], excluded: dict[str, Sequence[str]],
                 k: int = 60, top_k: int = 100):
        self.ranker, self.bm25_scores, self.sbert_scores = ranker, bm25_scores, sbert_scores
        self.excluded, self.k, self.top_k = excluded, k, top_k
        self.cache: dict[tuple[str, str], dict[str, Ranking]] = {}
        self.bm25_zero: list[tuple[str, str]] = []

    def prefetch(self, pairs: Sequence[tuple[str, str]], chunk: int = 128) -> None:
        todo = list(dict.fromkeys(p for p in pairs if p not in self.cache))
        for start in range(0, len(todo), chunk):
            part = todo[start:start + chunk]
            dense = self.sbert_scores([text for _, text in part])
            for (qid, text), s in zip(part, dense):
                self.add(qid, text, self.bm25_scores(text), s)

    def add(self, qid: str, text: str, bm25: np.ndarray, sbert: np.ndarray) -> None:
        ex = self.excluded[qid]
        if not np.asarray(bm25).any():
            self.bm25_zero.append((qid, text))
        lists = {"bm25": self.ranker.top_k(bm25, ex, self.top_k), "sbert": self.ranker.top_k(sbert, ex, self.top_k)}
        lists["fused"] = rrf([lists["bm25"], lists["sbert"]], k=self.k, top_k=self.top_k)
        self.cache[(qid, text)] = lists

    def lists(self, qid: str, text: str) -> dict[str, Ranking]:
        return self.cache[(qid, text)]

    def method(self, qid: str, texts: Sequence[str], multi: bool) -> dict[str, Ranking]:
        if not texts:
            raise ValueError(f"query {qid}: no query texts")
        if not multi:
            if len(texts) != 1:
                raise ValueError(f"query {qid}: single-text method got {len(texts)} texts")
            return self.lists(qid, texts[0])
        per = [self.lists(qid, t) for t in texts]
        return {r: rrf([p[r] for p in per], k=self.k, top_k=self.top_k) for r in RETRIEVERS}
