"""Time SBERT encoding on a fixed-seed sample of documents per domain and estimate full runtime.

Usage (from repo root, after `source ~/research/codeqa/env.sh`):
    python -m experiments.scripts.time_sbert

Two estimates: by document count, and by truncated token count (min(tokens,
max_seq_length)), which accounts for the sample's length mix. Writes
<output_dir>/timing.json.
"""
import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from experiments.src.bm25 import peak_rss_gb
from experiments.src.bright_data import load_config, load_corpus
from experiments.src.dense import load_model, make_encode_fn, token_lengths
from experiments.src.evaluation import run_metadata


def length_summary(lengths: np.ndarray, max_len: int) -> dict:
    return {"mean": float(lengths.mean()), "median": float(np.median(lengths)),
            "p90": float(np.percentile(lengths, 90)), "frac_truncated": float((lengths > max_len).mean()),
            "mean_truncated_len": float(np.minimum(lengths, max_len).mean())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/configs/sbert.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    data_cfg = load_config(cfg["data_config"])
    max_len, k = cfg["model"]["max_seq_length"], cfg["timing"]["sample_size"]

    model = load_model(cfg)
    encode = make_encode_fn(model, cfg)
    report = {}
    for domain in data_cfg["domains"]:
        corpus = load_corpus(data_cfg["dataset"], domain, data_cfg["revision"])
        t = time.perf_counter()
        lengths = token_lengths(model, corpus.contents)
        tokenize_s = time.perf_counter() - t

        sample = np.random.default_rng(cfg["timing"]["seed"]).choice(len(corpus), size=k, replace=False)
        texts = [corpus.contents[i] for i in sample]
        encode(texts[:cfg["encode"]["batch_size"]])  # warm-up, not timed
        torch.mps.synchronize()
        t = time.perf_counter()
        emb = encode(texts)
        torch.mps.synchronize()
        sample_s = time.perf_counter() - t

        n = len(corpus)
        tok_corpus = int(np.minimum(lengths, max_len).sum())
        tok_sample = int(np.minimum(lengths[sample], max_len).sum())
        report[domain] = {
            "documents": n, "sample_size": k, "sample_seed": cfg["timing"]["seed"],
            "sample_encode_s": sample_s, "sample_docs_per_s": k / sample_s,
            "estimate_full_min_by_count": sample_s / k * n / 60,
            "estimate_full_min_by_tokens": sample_s * tok_corpus / tok_sample / 60,
            "token_lengths_corpus": length_summary(lengths, max_len),
            "token_lengths_sample": length_summary(lengths[sample], max_len),
            "full_corpus_tokenize_s": tokenize_s,
            "embedding_shape": list(emb.shape),
            "mps_driver_allocated_gb": torch.mps.driver_allocated_memory() / 1024**3,
            "corpus_source": corpus.source,
        }
        print(json.dumps({domain: report[domain]}, indent=2), flush=True)

    out = Path(cfg["output_dir"]) / "timing.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = run_metadata() | {"versions": {p: version(p) for p in ("sentence-transformers", "transformers", "torch")}}
    out.write_text(json.dumps({"config": cfg, "metadata": meta, "peak_rss_gb": peak_rss_gb(),
                               "domains": report}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
