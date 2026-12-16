"""Ranking and scoring for BRIGHT, following BRIGHT's pytrec_eval-based evaluation.

Order of operations per query: drop excluded_ids, rank with a fixed tie-break,
keep the top 100, score with pytrec_eval.

Tie-break: score descending, then doc_id descending. This is trec_eval's own
tie order, so the saved ranking is exactly the ranking that gets scored, and
results stay comparable with BRIGHT (which passes raw scores to pytrec_eval).
To make that guaranteed rather than incidental, pytrec_eval receives
rank-derived scores built from the saved order.
"""
import json
import platform
import subprocess
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytrec_eval

from experiments.src.bright_data import Query

TOP_K = 100
NDCG_K = (10,)
RECALL_K = (1, 5, 10, 25, 100)
MEASURES = {f"ndcg_cut.{','.join(map(str, NDCG_K))}", f"recall.{','.join(map(str, RECALL_K))}"}
METRIC_NAMES = {f"ndcg_cut_{k}": f"nDCG@{k}" for k in NDCG_K} | {f"recall_{k}": f"Recall@{k}" for k in RECALL_K}

Ranking = list[tuple[str, float]]


class Ranker:
    """Turns a full score vector over one corpus into a top-k ranking."""

    def __init__(self, doc_ids: Sequence[str]):
        self.doc_ids = list(doc_ids)
        self.index = {d: i for i, d in enumerate(self.doc_ids)}
        if len(self.index) != len(self.doc_ids):
            raise ValueError("doc_ids are not unique")

    def top_k(self, scores: np.ndarray, excluded: Iterable[str] = (), k: int = TOP_K) -> Ranking:
        scores = np.asarray(scores, dtype=np.float64)
        if scores.shape != (len(self.doc_ids),):
            raise ValueError(f"expected {len(self.doc_ids)} scores, got shape {scores.shape}")
        if not np.isfinite(scores).all():
            raise ValueError("scores contain NaN or inf")

        keep = np.ones(len(scores), dtype=bool)
        keep[[self.index[d] for d in excluded]] = False  # KeyError on ids outside the corpus
        candidates = np.flatnonzero(keep)
        if len(candidates) > k:
            # Everything tied with the k-th best score must reach the tie-break.
            kth = np.partition(scores[candidates], -k)[-k]
            candidates = candidates[scores[candidates] >= kth]
        ranked = sorted(((self.doc_ids[i], float(scores[i])) for i in candidates),
                        key=lambda x: (x[1], x[0]), reverse=True)
        return ranked[:k]


def build_qrels(queries: list[Query]) -> dict[str, dict[str, int]]:
    qrels = {}
    for q in queries:
        if set(q.gold_ids) & set(q.excluded_ids):
            raise ValueError(f"query {q.id}: gold id is also excluded")
        qrels[q.id] = {g: 1 for g in q.gold_ids}
    return qrels


def evaluate(run: dict[str, Ranking], qrels: dict[str, dict[str, int]],
             excluded: dict[str, Iterable[str]] | None = None) -> dict:
    """Score a run. Every query in qrels must be in the run; none is silently dropped."""
    if set(run) != set(qrels):
        raise ValueError(f"run/qrels query mismatch: missing {sorted(set(qrels) - set(run))[:5]}, "
                         f"extra {sorted(set(run) - set(qrels))[:5]}")
    for qid, ranking in run.items():
        if len({d for d, _ in ranking}) != len(ranking):
            raise ValueError(f"query {qid}: duplicate doc ids in run")
    for qid, ex in (excluded or {}).items():
        leaked = set(ex) & {d for d, _ in run[qid]}
        if leaked:
            raise ValueError(f"query {qid}: excluded ids in run: {sorted(leaked)[:5]}")

    rank_scores = {qid: {d: float(len(r) - i) for i, (d, _) in enumerate(r)} for qid, r in run.items()}
    raw = pytrec_eval.RelevanceEvaluator(qrels, MEASURES).evaluate(rank_scores)
    # pytrec_eval omits queries whose run is empty; those score 0 on every metric.
    per_query = {qid: {name: raw.get(qid, {}).get(m, 0.0) for m, name in METRIC_NAMES.items()}
                 for qid in sorted(qrels, key=_qid_key)}
    mean = {name: float(np.mean([pq[name] for pq in per_query.values()])) for name in METRIC_NAMES.values()}
    return {"num_queries": len(per_query), "mean": mean, "per_query": per_query}


def run_metadata() -> dict:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()

    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {p: version(p) for p in ("datasets", "numpy", "pytrec-eval-terrier")},
        "evaluation": {"top_k": TOP_K, "ndcg_k": list(NDCG_K), "recall_k": list(RECALL_K),
                       "tie_break": "score desc, doc_id desc (trec_eval order)",
                       "excluded_ids": "removed before top-k"},
    }


def save_run(out_dir: str | Path, config: dict, runs: dict[str, dict[str, Ranking]], metrics: dict) -> Path:
    """Write run.json (top-k per domain and query id) and metrics.json, both carrying the config."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    header = {"config": config, "metadata": run_metadata()}
    results = {
        domain: {qid: {"doc_ids": [d for d, _ in r], "scores": [s for _, s in r]}
                 for qid, r in sorted(run.items(), key=lambda kv: _qid_key(kv[0]))}
        for domain, run in runs.items()
    }
    (out / "run.json").write_text(json.dumps({**header, "results": results}) + "\n", encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({**header, "metrics": metrics}, indent=2) + "\n", encoding="utf-8")
    return out


def load_run(path: str | Path) -> dict[str, dict[str, Ranking]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {domain: {qid: list(zip(r["doc_ids"], r["scores"])) for qid, r in run.items()}
            for domain, run in data["results"].items()}


def _qid_key(qid: str):
    return (0, int(qid), "") if qid.isdigit() else (1, 0, qid)
