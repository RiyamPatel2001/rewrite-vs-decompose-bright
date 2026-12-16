"""Run the BRIGHT SBERT baseline on one domain against its own corpus.

Usage (from repo root, after `source ~/research/codeqa/env.sh`):
    caffeinate -i python -m experiments.scripts.run_sbert --domain stackoverflow

Document embeddings are cached in shards under cache_root and reused on resume;
re-running after an interruption continues from the last finished shard.
Writes run.json and metrics.json to <output_dir>/<domain>/.
"""
import argparse
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from experiments.src.bm25 import peak_rss_gb
from experiments.src.bright_data import load_config, load_corpus, load_label_sets
from experiments.src.dense import (cosine_scores, encode_corpus_sharded, load_model, make_encode_fn,
                                   token_lengths)
from experiments.src.evaluation import Ranker, build_qrels, evaluate, save_run


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=["leetcode", "stackoverflow"])
    parser.add_argument("--config", default="experiments/configs/sbert.yaml")
    parser.add_argument("--require-cache", action="store_true",
                        help="fail instead of encoding if any document shard is not cached")
    args = parser.parse_args()
    cfg = load_config(args.config)
    data_cfg = load_config(cfg["data_config"])
    domain, max_len = args.domain, cfg["model"]["max_seq_length"]
    log = lambda msg: print(f"[{domain}] {msg}", flush=True)
    t_start = time.perf_counter()

    corpus = load_corpus(data_cfg["dataset"], domain, data_cfg["revision"])
    label_sets = load_label_sets(data_cfg, domain)  # checks gold-id totals per label set
    queries = label_sets["main"].queries
    expected = data_cfg["domains"][domain]
    assert (len(queries), len(corpus)) == (expected["expected_queries"], expected["expected_documents"])
    data_sources = {"corpus": corpus.source, "labels": {n: ls.source for n, ls in label_sets.items()},
                    "gold_ids_total": {n: ls.gold_ids_total for n, ls in label_sets.items()}}
    log(f"{len(queries)} queries, {len(corpus)} documents, corpus@{corpus.source['resolved_revision'][:8]}, "
        + ", ".join(f"{n}@{ls.source['resolved_revision'][:8]}={ls.gold_ids_total} gold" for n, ls in label_sets.items()))

    model = load_model(cfg)
    encode = make_encode_fn(model, cfg)
    versions = {p: version(p) for p in ("sentence-transformers", "transformers", "torch", "scikit-learn")}
    cache_dir = (Path(cfg["cache_root"]).expanduser() / domain /
                 f"model-{cfg['model']['revision'][:12]}_data-{data_cfg['revision'][:12]}"
                 f"_len{max_len}_bs{cfg['encode']['batch_size']}_shard{cfg['shard_size']}")
    meta = {"model": cfg["model"], "encode": cfg["encode"], "dataset": data_cfg["dataset"],
            "data_revision": corpus.source["resolved_revision"], "domain": domain, "versions": versions}

    mps_peak = [0.0]
    def sample_mps():
        mps_peak[0] = max(mps_peak[0], torch.mps.driver_allocated_memory() / 1024**3)

    try:
        t = time.perf_counter()
        doc_emb, shard_stats = encode_corpus_sharded(
            encode, corpus.ids, corpus.contents, cache_dir, cfg["shard_size"], cfg["encode"]["batch_size"],
            cfg["model"]["dim"], meta, log=log, after_shard=sample_mps,
            verify_sample=cfg["cache_verify"]["sample_size"], verify_seed=cfg["cache_verify"]["seed"],
            verify_max_abs_diff=cfg["cache_verify"]["max_abs_diff"], require_cached=args.require_cache)
        docs_s = time.perf_counter() - t

        t = time.perf_counter()
        query_emb = encode([q.query for q in queries])
        sample_mps()
        queries_s = time.perf_counter() - t
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            log(f"MPS OUT OF MEMORY: {e}\nStopping. Batch size and max length were not changed.")
            return 2
        raise

    t = time.perf_counter()
    scores = cosine_scores(query_emb, doc_emb)
    ranker = Ranker(corpus.ids)
    run, tie_at_cut = {}, []
    for q, s in zip(queries, scores):
        ranking = ranker.top_k(s, q.excluded_ids, cfg["top_k"])
        run[q.id] = ranking
        kth = ranking[-1][1]
        tied = int((s == kth).sum()) - sum(1 for e in set(q.excluded_ids) if s[ranker.index[e]] == kth)
        if sum(1 for _, x in ranking if x == kth) < tied:
            tie_at_cut.append(q.id)
    rank_s = time.perf_counter() - t

    excluded = {q.id: q.excluded_ids for q in queries}
    metrics = {name: evaluate(run, build_qrels(ls.queries), excluded) for name, ls in label_sets.items()}
    published = cfg["published_ndcg_at_10"][domain]
    comparison = {name: {"ours_ndcg@10_x100": round(100 * m["mean"]["nDCG@10"], 2), "published": published,
                         "gap_points": round(100 * m["mean"]["nDCG@10"] - published, 2)}
                  for name, m in metrics.items()}

    t = time.perf_counter()
    doc_len = token_lengths(model, corpus.contents)
    q_len = token_lengths(model, [q.query for q in queries])
    lengths_s = time.perf_counter() - t

    profile = {"encode_documents_s": docs_s, **shard_stats, "encode_queries_s": queries_s,
               "score_and_rank_s": rank_s, "token_length_check_s": lengths_s,
               "total_s": time.perf_counter() - t_start, "peak_rss_gb": peak_rss_gb(),
               "mps_driver_allocated_gb_max_sampled": mps_peak[0]}
    diagnostics = {"documents_truncated": int((doc_len > max_len).sum()),
                   "queries_truncated": int((q_len > max_len).sum()),
                   "queries_with_score_tie_at_top_k_cut": tie_at_cut}

    out = save_run(Path(cfg["output_dir"]) / domain,
                   {"sbert": cfg, "data": data_cfg, "domain": domain, "config_path": args.config},
                   {domain: run},
                   {domain: {"label_sets": metrics, "published_comparison": comparison, "profile": profile,
                             "diagnostics": diagnostics, "versions": versions, "data_sources": data_sources}})
    print(json.dumps({"domain": domain,
                      "mean": {n: {k: round(v, 4) for k, v in m["mean"].items()} for n, m in metrics.items()},
                      "published_comparison": comparison, "profile": profile, "diagnostics": diagnostics,
                      "versions": versions, "data_sources": data_sources}, indent=2))
    print(f"Saved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
