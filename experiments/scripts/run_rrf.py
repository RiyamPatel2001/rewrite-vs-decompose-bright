"""R3: fuse the saved BM25 and SBERT top-100 runs of one domain with RRF.

Usage (from repo root, after `source ~/research/codeqa/env.sh`):
    python -m experiments.scripts.run_rrf --domain leetcode

Before fusing, checks that every input run was produced from the same corpus and
label files that are loaded now, and that re-scoring each saved input run
reproduces its saved metrics exactly. Writes run.json and metrics.json to
<output_dir>/<domain>/.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from experiments.src.bright_data import load_config, load_label_sets
from experiments.src.evaluation import build_qrels, evaluate, load_run, save_run
from experiments.src.fusion import rrf


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_input(name: str, root: str, domain: str, data_sources: dict, label_sets: dict, excluded: dict):
    run_path, metrics_path = Path(root) / domain / "run.json", Path(root) / domain / "metrics.json"
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    m = saved["metrics"][domain]
    if m.get("data_sources") != data_sources:
        raise ValueError(f"{name}: data_sources differ from the data loaded now")
    run = load_run(run_path)[domain]
    for ls_name, ls in label_sets.items():
        if evaluate(run, build_qrels(ls.queries), excluded) != m["label_sets"][ls_name]:
            raise ValueError(f"{name}: re-scoring the saved run does not reproduce saved {ls_name} metrics")
    info = {"run_path": str(run_path), "run_sha256": sha256(run_path), "metrics_sha256": sha256(metrics_path),
            "git_commit": saved["metadata"]["git_commit"], "git_dirty": saved["metadata"]["git_dirty"]}
    return run, m["label_sets"], info


def compare(fused: dict, base: dict, metric: str = "nDCG@10") -> dict:
    diffs = [fused["per_query"][q][metric] - base["per_query"][q][metric] for q in fused["per_query"]]
    return {"metric": metric, "wins": sum(d > 0 for d in diffs), "ties": sum(d == 0 for d in diffs),
            "losses": sum(d < 0 for d in diffs), "mean_diff": float(np.mean(diffs))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=["leetcode", "stackoverflow"])
    parser.add_argument("--config", default="experiments/configs/rrf.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    data_cfg = load_config(cfg["data_config"])
    domain, k, top_k = args.domain, cfg["fusion"]["k"], cfg["top_k"]
    t_start = time.perf_counter()

    label_sets = load_label_sets(data_cfg, domain)  # checks gold-id totals per label set
    queries = label_sets["main"].queries
    assert len(queries) == data_cfg["domains"][domain]["expected_queries"]
    excluded = {q.id: q.excluded_ids for q in queries}
    # The corpus file is checked through the inputs' recorded sha256; it is not needed to fuse.
    data_sources = None
    inputs, input_info = {}, {}
    for name, root in cfg["inputs"].items():
        m = json.loads((Path(root) / domain / "metrics.json").read_text(encoding="utf-8"))["metrics"][domain]
        data_sources = data_sources or m["data_sources"]
        inputs[name] = load_input(name, root, domain, data_sources, label_sets, excluded)
        input_info[name] = inputs[name][2]
    loaded = {"labels": {n: ls.source for n, ls in label_sets.items()},
              "gold_ids_total": {n: ls.gold_ids_total for n, ls in label_sets.items()}}
    if {key: data_sources[key] for key in loaded} != loaded:
        raise ValueError("input runs' label sources differ from the labels loaded now")

    names = list(inputs)
    run, overlap, union_size = {}, [], []
    for q in queries:
        lists = [inputs[n][0][q.id] for n in names]
        run[q.id] = rrf(lists, k=k, top_k=top_k)
        sets = [{d for d, _ in r} for r in lists]
        overlap.append(len(set.intersection(*sets)))
        union_size.append(len(set.union(*sets)))
    union_recall = {}
    for ls_name, ls in label_sets.items():
        per_q = []
        for q in ls.queries:
            union = set().union(*({d for d, _ in inputs[n][0][q.id]} for n in names))
            per_q.append(len(union & set(q.gold_ids)) / len(q.gold_ids))
        union_recall[ls_name] = float(np.mean(per_q))

    metrics = {name: evaluate(run, build_qrels(ls.queries), excluded) for name, ls in label_sets.items()}
    vs_inputs = {ls_name: {n: compare(metrics[ls_name], inputs[n][1][ls_name]) for n in names}
                 for ls_name in label_sets}
    input_means = {n: {ls_name: inputs[n][1][ls_name]["mean"] for ls_name in label_sets} for n in names}
    diagnostics = {"top_k_overlap_mean": float(np.mean(overlap)), "top_k_overlap_min_max": [min(overlap), max(overlap)],
                   "union_size_mean": float(np.mean(union_size)),
                   "union_recall_mean (all docs in either top-k list)": union_recall,
                   "per_query_vs_inputs": vs_inputs}
    profile = {"total_s": time.perf_counter() - t_start}

    out = save_run(Path(cfg["output_dir"]) / domain,
                   {"rrf": cfg, "data": data_cfg, "domain": domain, "config_path": args.config, "inputs": input_info},
                   {domain: run},
                   {domain: {"label_sets": metrics, "input_means": input_means, "diagnostics": diagnostics,
                             "profile": profile, "data_sources": data_sources}})
    print(json.dumps({"domain": domain,
                      "mean": {n: {m: round(v, 4) for m, v in r["mean"].items()} for n, r in metrics.items()},
                      "input_ndcg@10": {n: {ls: round(v["nDCG@10"], 4) for ls, v in d.items()} for n, d in input_means.items()},
                      "diagnostics": diagnostics, "inputs": input_info}, indent=2))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
