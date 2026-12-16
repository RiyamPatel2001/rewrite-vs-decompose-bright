"""BM25 exactly as in BRIGHT's retrieval_bm25 (retrievers.py, xlang-ai/BRIGHT@d99e8391).

pyserini's default Lucene analyzer, gensim LuceneBM25Model weights on both the
documents and the query, and a dot product via SparseMatrixSimilarity. The only
departure is that token lists are freed once converted to bag-of-words, which
lowers peak memory and does not change any score.

Needs JAVA_HOME pointing at a Java 21 runtime (set by env.sh).
"""
import resource
import time

import numpy as np


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3  # bytes on macOS


class BrightBM25:
    def __init__(self, k1: float = 0.9, b: float = 0.4):
        from pyserini import analysis

        self.k1, self.b = k1, b
        self.analyzer = analysis.Analyzer(analysis.get_lucene_analyzer())
        self.profile: dict[str, float] = {}

    def tokenize(self, text: str) -> list[str]:
        return self.analyzer.analyze(text)

    def build(self, documents: list[str]) -> None:
        from gensim.corpora import Dictionary
        from gensim.models import LuceneBM25Model
        from gensim.similarities import SparseMatrixSimilarity

        t = time.perf_counter()
        corpus = [self.tokenize(x) for x in documents]
        self.profile |= {"tokenize_s": time.perf_counter() - t, "peak_rss_gb_after_tokenize": peak_rss_gb()}

        t = time.perf_counter()
        self.dictionary = Dictionary(corpus)
        self.model = LuceneBM25Model(dictionary=self.dictionary, k1=self.k1, b=self.b)
        bows = list(map(self.dictionary.doc2bow, corpus))
        del corpus
        self.index = SparseMatrixSimilarity(self.model[bows], num_docs=len(bows), num_terms=len(self.dictionary),
                                            normalize_queries=False, normalize_documents=False)
        self.profile |= {"index_s": time.perf_counter() - t, "peak_rss_gb_after_index": peak_rss_gb(),
                         "vocabulary_size": len(self.dictionary), "avgdl": self.model.avgdl}

    def scores(self, query: str) -> np.ndarray:
        bm25_query = self.model[self.dictionary.doc2bow(self.tokenize(query))]
        return np.asarray(self.index[bm25_query])
