"""Retrieve and score R4-R7 query texts (and the exploratory number-removed variants) for one domain.

Usage (from repo root, after `source ~/research/codeqa/env.sh`):
    caffeinate -i python -m experiments.scripts.run_llm_retrieval --domain leetcode

First reproduces R1/R2/R3 for the original queries through this code path and
stops if any list or score differs from the committed runs. SBERT corpus
embeddings must already be cached (require_cached). Writes, per model, method
and retriever, run.json and metrics.json to
<output_dir>/<model>/<method>/<retriever>/<domain>/, and per-sub-query lists for
multi-text methods to <output_dir>/<model>/<method>/subqueries/<domain>.json.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from experiments.src.bm25 import BrightBM25, peak_rss_gb
from experiments.src.bright_data import load_config, load_corpus, load_label_sets
from experiments.src.dense import cosine_scores, encode_corpus_sharded, load_model, make_encode_fn
from experiments.src.evaluation import Ranker, build_qrels, evaluate, load_run, run_metadata, save_run
from experiments.src.llm_retrieval import RETRIEVERS, TextRetriever, nonum_queries
from experiments.src.reformulation import read_rows


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_query_texts(cfg: dict, domain: str, queries) -> tuple[dict, dict]:
    """{(model, method): {qid: [texts]}} plus provenance of every query file."""
    texts, sources = {}, {}
    ids = {q.id for q in queries}
    for model, methods in cfg["query_runs"].items():
        for method in methods:
            path = Path(cfg["queries_dir"]) / model / method / f"{domain}.jsonl"
            rows = read_rows(path)
            if set(rows) != ids:
                raise ValueError(f"{path}: query ids do not match the {domain} queries")
            texts[(model, method)] = {qid: r["queries"] for qid, r in rows.items()}
            header = json.loads(path.with_suffix(".config.json").read_text(encoding="utf-8"))
            sources[f"{model}/{method}"] = {"file": str(path), "sha256": file_sha256(path),
                                            "config_hash": header["config_hash"],
                                            "generated_at_commit": header["metadata"]["git_commit"]}
    return texts, sources


def check_r3(cfg: dict, domain: str, retr: TextRetriever, queries) -> dict:
    """Original queries through this code path must equal the committed R1, R2 and R3 runs exactly."""
    report = {}
    for r in RETRIEVERS:
        committed = load_run(Path(cfg["r3_check"][r]) / domain / "run.json")[domain]
        mismatched = [q.id for q in queries if retr.lists(q.id, q.query)[r] != committed[q.id]]
        report[r] = {"queries": len(queries), "mismatched": mismatched}
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=["leetcode", "stackoverflow"])
    parser.add_argument("--config", default="experiments/configs/llm_retrieval.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    data_cfg, bm25_cfg, sb_cfg = (load_config(cfg[k]) for k in ("data_config", "bm25_config", "sbert_config"))
    domain = args.domain
    log = lambda msg: print(f"[{domain}] {msg}", flush=True)  # noqa: E731
    t_start = time.perf_counter()

    corpus = load_corpus(data_cfg["dataset"], domain, data_cfg["revision"])
    label_sets = load_label_sets(data_cfg, domain)
    queries = label_sets["main"].queries
    expected = data_cfg["domains"][domain]
    assert (len(queries), len(corpus)) == (expected["expected_queries"], expected["expected_documents"])
    data_sources = {"corpus": corpus.source, "labels": {n: ls.source for n, ls in label_sets.items()},
                    "gold_ids_total": {n: ls.gold_ids_total for n, ls in label_sets.items()}}
    excluded = {q.id: q.excluded_ids for q in queries}
    texts, query_sources = load_query_texts(cfg, domain, queries)
    log(f"{len(queries)} queries, {len(corpus)} documents; query files: {len(query_sources)}")

    # BM25 exactly as run_bm25
    t = time.perf_counter()
    bm25 = BrightBM25(k1=bm25_cfg["retriever"]["k1"], b=bm25_cfg["retriever"]["b"])
    bm25.build(corpus.contents)
    bm25_build_s = time.perf_counter() - t
    log(f"BM25 index built in {bm25_build_s:.0f}s")

    # SBERT exactly as run_sbert, cache required
    model = load_model(sb_cfg)
    encode = make_encode_fn(model, sb_cfg)
    versions = {p: version(p) for p in ("sentence-transformers", "transformers", "torch", "scikit-learn")}
    cache_dir = (Path(sb_cfg["cache_root"]).expanduser() / domain /
                 f"model-{sb_cfg['model']['revision'][:12]}_data-{data_cfg['revision'][:12]}"
                 f"_len{sb_cfg['model']['max_seq_length']}_bs{sb_cfg['encode']['batch_size']}_shard{sb_cfg['shard_size']}")
    meta = {"model": sb_cfg["model"], "encode": sb_cfg["encode"], "dataset": data_cfg["dataset"],
            "data_revision": corpus.source["resolved_revision"], "domain": domain, "versions": versions}
    try:
        doc_emb, shard_stats = encode_corpus_sharded(
            encode, corpus.ids, corpus.contents, cache_dir, sb_cfg["shard_size"], sb_cfg["encode"]["batch_size"],
            sb_cfg["model"]["dim"], meta, log=log, verify_sample=sb_cfg["cache_verify"]["sample_size"],
            verify_seed=sb_cfg["cache_verify"]["seed"], verify_max_abs_diff=sb_cfg["cache_verify"]["max_abs_diff"],
            require_cached=True)
        # Original queries: one encode call and one cosine call over all queries, as in run_sbert.
        orig_dense = cosine_scores(encode([q.query for q in queries]), doc_emb)
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            log(f"MPS OUT OF MEMORY: {e}\nStopping. Batch size and max length were not changed.")
            return 2
        raise

    ranker = Ranker(corpus.ids)
    retr = TextRetriever(ranker, bm25.scores, lambda ts: cosine_scores(encode(ts), doc_emb), excluded,
                         k=cfg["rrf_k"], top_k=cfg["top_k"])
    for q, s in zip(queries, orig_dense):
        retr.add(q.id, q.query, bm25.scores(q.query), s)
    r3 = check_r3(cfg, domain, retr, queries)
    log(f"R3 reproduction: {json.dumps({r: len(v['mismatched']) for r, v in r3.items()})} mismatched")
    if any(v["mismatched"] for v in r3.values()):
        log("R3 REPRODUCTION FAILED. Stopping without scoring anything.\n" + json.dumps(r3))
        return 3

    # Query texts per (model, method[, variant])
    pattern = re.compile(cfg["exploratory_nonum"]["pattern"])
    jobs, nonum_info = {}, {}
    for (m, meth), per_q in texts.items():
        jobs[(m, meth)] = per_q
        if domain in cfg["exploratory_nonum"]["domains"] and meth in cfg["exploratory_nonum"]["methods"]:
            variant, info = {}, {}
            for q in queries:
                variant[q.id], info[q.id] = nonum_queries(per_q[q.id], q.query, pattern)
            jobs[(m, f"{meth}_nonum")] = variant
            nonum_info[f"{m}/{meth}_nonum"] = {
                "queries_changed": sum(i["changed"] > 0 for i in info.values()),
                "subqueries_changed": sum(i["changed"] for i in info.values()),
                "subqueries_dropped": sum(i["dropped"] for i in info.values()),
                "fell_back_to_original": [qid for qid, i in info.items() if i["fell_back_to_original"]]}

    t = time.perf_counter()
    pairs = [(qid, text) for per_q in jobs.values() for qid, ts in per_q.items() for text in ts]
    log(f"retrieving {len(set(pairs) - set(retr.cache))} new (query, text) pairs")
    try:
        retr.prefetch(pairs)
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            log(f"MPS OUT OF MEMORY: {e}\nStopping. Batch size and max length were not changed.")
            return 2
        raise
    retrieve_s = time.perf_counter() - t
    log(f"retrieval done in {retrieve_s:.0f}s")

    summary = {}
    qrels = {n: build_qrels(ls.queries) for n, ls in label_sets.items()}
    for (m, meth), per_q in jobs.items():
        multi = meth.split("_")[0] in cfg["multi_methods"]
        runs = {r: {} for r in RETRIEVERS}
        for q in queries:
            lists = retr.method(q.id, per_q[q.id], multi)
            for r in RETRIEVERS:
                runs[r][q.id] = lists[r]
        base = Path(cfg["output_dir"]) / m / meth
        for r in RETRIEVERS:
            metrics = {n: evaluate(runs[r], qrels[n], excluded) for n in label_sets}
            save_run(base / r / domain,
                     {"llm_retrieval": cfg, "data": data_cfg, "bm25": bm25_cfg, "sbert": sb_cfg, "domain": domain,
                      "model": m, "method": meth, "retriever": r, "config_path": args.config,
                      "query_file": query_sources[f"{m}/{meth.split('_')[0]}"]},
                     {domain: runs[r]},
                     {domain: {"label_sets": metrics, "data_sources": data_sources,
                               "nonum": nonum_info.get(f"{m}/{meth}")}})
            summary[f"{m}/{meth}/{r}"] = {n: round(100 * v["mean"]["nDCG@10"], 2) for n, v in metrics.items()}
        if multi:
            sub = {q.id: [{"text": t, **{r: [d for d, _ in retr.lists(q.id, t)[r]] for r in RETRIEVERS}}
                          for t in per_q[q.id]] for q in queries}
            (base / "subqueries").mkdir(parents=True, exist_ok=True)
            (base / "subqueries" / f"{domain}.json").write_text(json.dumps(sub) + "\n", encoding="utf-8")

    report = {"domain": domain, "r3_check": r3, "nonum": nonum_info, "query_sources": query_sources,
              "bm25_all_zero_pairs": len(retr.bm25_zero), "pairs_retrieved": len(retr.cache),
              "profile": {"bm25_build_s": bm25_build_s, **shard_stats, "retrieve_s": retrieve_s,
                          "total_s": time.perf_counter() - t_start, "peak_rss_gb": peak_rss_gb(),
                          "mps_driver_allocated_gb": torch.mps.driver_allocated_memory() / 1024**3},
              "metadata": run_metadata() | {"versions": versions}, "ndcg@10_x100": summary}
    out = Path(cfg["output_dir"]) / f"retrieval_report_{domain}.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("r3_check", "nonum", "bm25_all_zero_pairs", "pairs_retrieved", "profile")},
                     indent=2))
    print(f"Saved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
