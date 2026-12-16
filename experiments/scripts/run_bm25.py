"""Run the BRIGHT BM25 baseline on one domain against its own corpus.

Usage (from repo root, after `source ~/research/codeqa/env.sh`):
    python -m experiments.scripts.run_bm25 --domain stackoverflow

Run one domain per process so peak memory is per domain. Writes run.json and
metrics.json to <output_dir>/<domain>/.
"""
import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

from experiments.src.bm25 import BrightBM25, peak_rss_gb
from experiments.src.bright_data import load_config, load_corpus, load_label_sets
from experiments.src.evaluation import Ranker, build_qrels, evaluate, save_run


def java_versions() -> dict:
    from jnius import autoclass

    return {"lucene": autoclass("org.apache.lucene.util.Version").LATEST.toString(),
            "java": autoclass("java.lang.System").getProperty("java.version")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=["leetcode", "stackoverflow"])
    parser.add_argument("--config", default="experiments/configs/bm25.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    data_cfg = load_config(cfg["data_config"])
    domain, top_k = args.domain, cfg["top_k"]
    t_start = time.perf_counter()

    t = time.perf_counter()
    corpus = load_corpus(data_cfg["dataset"], domain, data_cfg["revision"])
    label_sets = load_label_sets(data_cfg, domain)  # checks gold-id totals per label set
    queries = label_sets["main"].queries
    expected = data_cfg["domains"][domain]
    assert (len(queries), len(corpus)) == (expected["expected_queries"], expected["expected_documents"])
    load_s = time.perf_counter() - t
    data_sources = {"corpus": corpus.source, "labels": {n: ls.source for n, ls in label_sets.items()},
                    "gold_ids_total": {n: ls.gold_ids_total for n, ls in label_sets.items()}}
    print(f"[{domain}] {len(queries)} queries, {len(corpus)} documents, "
          + ", ".join(f"{n}@{ls.source['resolved_revision'][:8]}={ls.gold_ids_total} gold" for n, ls in label_sets.items()),
          flush=True)

    bm25 = BrightBM25(k1=cfg["retriever"]["k1"], b=cfg["retriever"]["b"])
    bm25.build(corpus.contents)
    print(f"[{domain}] index built: {bm25.profile}", flush=True)

    t = time.perf_counter()
    ranker = Ranker(corpus.ids)
    run, all_zero, tie_at_cut = {}, [], []
    for q in queries:
        scores = bm25.scores(q.query)
        ranking = ranker.top_k(scores, q.excluded_ids, top_k)
        run[q.id] = ranking
        if not scores.any():
            all_zero.append(q.id)
        # Does a group of equal scores straddle the top-k cut? (tie-break decides membership)
        kth = ranking[-1][1]
        tied_eligible = int((scores == kth).sum()) - sum(1 for e in set(q.excluded_ids) if scores[ranker.index[e]] == kth)
        if sum(1 for _, s in ranking if s == kth) < tied_eligible:
            tie_at_cut.append(q.id)
    query_s = time.perf_counter() - t

    t = time.perf_counter()
    excluded = {q.id: q.excluded_ids for q in queries}
    metrics = {name: evaluate(run, build_qrels(ls.queries), excluded) for name, ls in label_sets.items()}
    eval_s = time.perf_counter() - t

    published = cfg["published_ndcg_at_10"][domain]
    comparison = {name: {"ours_ndcg@10_x100": round(100 * m["mean"]["nDCG@10"], 2), "published": published,
                         "gap_points": round(100 * m["mean"]["nDCG@10"] - published, 2)}
                  for name, m in metrics.items()}
    profile = {"load_data_s": load_s, **bm25.profile, "query_and_rank_s": query_s, "evaluate_s": eval_s,
               "total_s": time.perf_counter() - t_start, "peak_rss_gb": peak_rss_gb(),
               "query_s_mean": query_s / len(queries)}
    diagnostics = {"queries_with_all_zero_scores": all_zero, "queries_with_score_tie_at_top_k_cut": tie_at_cut}
    versions = {p: version(p) for p in ("pyserini", "gensim", "scipy", "pyjnius")} | java_versions()

    out = save_run(Path(cfg["output_dir"]) / domain,
                   {"bm25": cfg, "data": data_cfg, "domain": domain, "config_path": args.config},
                   {domain: run},
                   {domain: {"label_sets": metrics, "published_comparison": comparison, "profile": profile,
                             "diagnostics": diagnostics, "versions": versions, "data_sources": data_sources}})

    print(json.dumps({"domain": domain,
                      "mean": {n: {k: round(v, 4) for k, v in m["mean"].items()} for n, m in metrics.items()},
                      "published_comparison": comparison, "profile": profile,
                      "diagnostics": diagnostics, "versions": versions}, indent=2))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
