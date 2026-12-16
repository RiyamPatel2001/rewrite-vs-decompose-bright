"""Exploratory: fuse the saved fused R3 run with each saved fused R5/R5b/R6/R7 run (RRF, k=60).

Usage (from repo root, after `source ~/research/codeqa/env.sh`):
    python -m experiments.scripts.run_r3_fusion --domain leetcode

Retrieves nothing. Each method run is checked against its sha256 in the
llm_retrieval manifest before use. Writes run.json and metrics.json per model and
method to <output_dir>/<model>/<method>/<domain>/, and the paired-bootstrap
differences from R3 to <output_dir>/analysis_<domain>.json.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.src.analysis import bootstrap_indices, paired_diff
from experiments.src.bright_data import load_config, load_label_sets
from experiments.src.evaluation import Ranking, build_qrels, evaluate, load_run, run_metadata, save_run
from experiments.src.fusion import rrf


def fuse_runs(a: dict[str, Ranking], b: dict[str, Ranking], k: int, top_k: int) -> dict[str, Ranking]:
    if set(a) != set(b):
        raise ValueError("runs cover different query ids")
    return {qid: rrf([a[qid], b[qid]], k=k, top_k=top_k) for qid in a}


def verified_path(path: Path, manifest: dict) -> str:
    entry = {e["path"]: e["sha256"] for e in manifest["files"]}.get(str(path))
    if entry is None:
        raise ValueError(f"{path} is not in the manifest")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != entry:
        raise ValueError(f"{path}: sha256 differs from the manifest")
    return digest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=["leetcode", "stackoverflow"])
    parser.add_argument("--config", default="experiments/configs/r3_fusion.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    data_cfg = load_config(cfg["data_config"])
    domain, bs = args.domain, cfg["bootstrap"]
    label_sets = load_label_sets(data_cfg, domain)
    queries = label_sets["main"].queries
    excluded = {q.id: q.excluded_ids for q in queries}
    qrels = {n: build_qrels(ls.queries) for n, ls in label_sets.items()}
    manifest = json.loads(Path(cfg["method_runs_manifest"]).read_text(encoding="utf-8"))

    r3_path = Path(cfg["r3_run"]) / domain / "run.json"
    r3 = load_run(r3_path)[domain]
    r3_metrics = {n: evaluate(r3, qrels[n], excluded) for n in label_sets}
    committed = json.loads((Path(cfg["r3_run"]) / domain / "metrics.json").read_text())["metrics"][domain]["label_sets"]
    if r3_metrics != committed:
        raise ValueError("re-scoring the saved R3 run does not reproduce its committed metrics")
    qids = list(r3_metrics["main"]["per_query"])
    idx = bootstrap_indices(len(qids), bs["resamples"], bs["seed"])
    per_q = lambda m, ls: np.array([m[ls]["per_query"][q]["nDCG@10"] for q in qids])  # noqa: E731

    results = {}
    for model in cfg["models"]:
        for method in cfg["methods"]:
            path = Path(cfg["method_runs"]) / model / method / "fused" / domain / "run.json"
            sha = verified_path(path, manifest)
            fused = fuse_runs(r3, load_run(path)[domain], cfg["rrf_k"], cfg["top_k"])
            metrics = {n: evaluate(fused, qrels[n], excluded) for n in label_sets}
            save_run(Path(cfg["output_dir"]) / model / method / domain,
                     {"r3_fusion": cfg, "data": data_cfg, "domain": domain, "model": model, "method": method,
                      "inputs": {"r3": str(r3_path), "method": str(path), "method_sha256": sha},
                      "config_path": args.config},
                     {domain: fused}, {domain: {"label_sets": metrics}})
            results[f"{model}/{method}"] = {
                n: {"mean": metrics[n]["mean"],
                    "minus_r3": paired_diff(per_q(metrics, n), per_q(r3_metrics, n), idx, bs["ci"])}
                for n in label_sets}

    out = Path(cfg["output_dir"]) / f"analysis_{domain}.json"
    out.write_text(json.dumps({"domain": domain, "n_queries": len(qids), "bootstrap": bs,
                               "r3_mean": {n: m["mean"] for n, m in r3_metrics.items()},
                               "comparisons": results, "metadata": run_metadata()}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
