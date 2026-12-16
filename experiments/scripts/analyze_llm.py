"""Primary, exploratory and router analysis for one domain, from saved runs only.

Usage (from repo root, after `source ~/research/codeqa/env.sh`):
    python -m experiments.scripts.analyze_llm --domain leetcode

Reads the committed R1-R3 runs and the R4-R7 runs written by run_llm_retrieval;
retrieves nothing. Writes <analysis.output_dir>/<domain>.json.
"""
import argparse
import json
import statistics
from importlib.metadata import version
from pathlib import Path

import numpy as np

from experiments.src.analysis import (bootstrap_indices, cv_router, headroom_report, paired_diff, router_labels,
                                      router_report, score_gap, top10_overlap)
from experiments.src.bright_data import load_config, load_label_sets
from experiments.src.evaluation import load_run, run_metadata
from experiments.src.reformulation import read_rows


def load_metrics(path: Path, domain: str) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["metrics"][domain]["label_sets"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=["leetcode", "stackoverflow"])
    parser.add_argument("--config", default="experiments/configs/llm_retrieval.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    a = cfg["analysis"]
    data_cfg = load_config(cfg["data_config"])
    domain, metric, ci = args.domain, a["metric"], a["bootstrap"]["ci"]
    label_sets = load_label_sets(data_cfg, domain)
    queries = label_sets["main"].queries
    out_root = Path(cfg["output_dir"])

    # ---- per-run metrics: R3 (+ R1, R2) and every generated method ----
    metrics = {}  # name -> retriever -> label set -> metrics
    metrics["r3"] = {r: load_metrics(Path(cfg["r3_check"][r]) / domain / "metrics.json", domain) for r in cfg["retrievers"]}
    for model, methods in cfg["query_runs"].items():
        names = list(methods)
        if domain in cfg["exploratory_nonum"]["domains"]:
            names += [f"{m}_nonum" for m in methods if m in cfg["exploratory_nonum"]["methods"]]
        for meth in names:
            metrics[f"{model}/{meth}"] = {r: load_metrics(out_root / model / meth / r / domain / "metrics.json", domain)
                                          for r in cfg["retrievers"]}
    qids = list(metrics["r3"]["fused"]["main"]["per_query"])
    qmap = {q.id: q for q in queries}
    assert len(qids) == len(qmap) and set(qids) == set(qmap)

    def per_query(name: str, labels: str, retriever: str = "fused") -> np.ndarray:
        pq = metrics[name][retriever][labels]["per_query"]
        assert list(pq) == qids
        return np.array([pq[q][metric] for q in qids])

    idx = bootstrap_indices(len(qids), a["bootstrap"]["resamples"], a["bootstrap"]["seed"])
    tables = {name: {r: {ls: m["mean"] for ls, m in by_r.items()} for r, by_r in rs.items()}
              for name, rs in metrics.items()}

    # ---- primary: per model, per label set, fused ----
    primary = {}
    models = [a["primary_model"]] + a["sensitivity_models"]
    for ls in label_sets:
        r3 = per_query("r3", ls)
        primary[ls] = {"r4_minus_r3": paired_diff(per_query("flan-t5-base/r4", ls), r3, idx, ci)}
        for model in models:
            p = {m: per_query(f"{model}/{m}", ls) for m in ("r5", "r5b", "r6", "r7")}
            primary[ls][model] = {
                "minus_r3": {m: paired_diff(v, r3, idx, ci) for m, v in p.items()},
                "headroom": headroom_report(p["r5"], p["r6"], p["r5b"], idx, ci),
                "oracle_mean": float(np.maximum(p["r5"], p["r6"]).mean()),
                "noise_control_mean": float(np.maximum(p["r5"], p["r5b"]).mean()),
            }

    # ---- exploratory (declared): number-removed variants vs their primary counterparts ----
    exploratory = {}
    if domain in cfg["exploratory_nonum"]["domains"]:
        for ls in label_sets:
            for model in models:
                for m in cfg["exploratory_nonum"]["methods"]:
                    base, nonum = per_query(f"{model}/{m}", ls), per_query(f"{model}/{m}_nonum", ls)
                    exploratory.setdefault(ls, {})[f"{model}/{m}"] = {
                        "nonum_minus_primary": paired_diff(nonum, base, idx, ci),
                        "nonum_minus_r3": paired_diff(nonum, per_query("r3", ls), idx, ci)}

    # ---- router (secondary): main labels, fused ----
    orig = {r: load_run(Path(cfg["r3_check"][r]) / domain / "run.json")[domain] for r in ("bm25", "sbert")}
    words = np.array([len(qmap[q].query.split()) for q in qids], dtype=float)
    gaps, zeroed = {}, {}
    for r in ("bm25", "sbert"):
        vals = [score_gap([s for _, s in orig[r][q]]) for q in qids]
        gaps[r] = np.array([v for v, _ in vals])
        zeroed[r] = [q for q, (_, z) in zip(qids, vals) if z]
    overlap_a = np.array([top10_overlap([d for d, _ in orig["bm25"][q]], [d for d, _ in orig["sbert"][q]]) for q in qids])
    router = {"score_gap_zeroed": {r: {"count": len(z), "query_ids": z} for r, z in zeroed.items()}}
    for model in models:
        r5, r6, r5b = (per_query(f"{model}/{m}", "main") for m in ("r5", "r6", "r5b"))
        y, w = router_labels(r5, r6)
        fused = {m: load_run(out_root / model / m / "fused" / domain / "run.json")[domain] for m in ("r5", "r5b")}
        overlap_b = np.array([top10_overlap([d for d, _ in fused["r5"][q]], [d for d, _ in fused["r5b"][q]]) for q in qids])
        feats = {"query_words": words, "bm25_score_gap": gaps["bm25"], "sbert_score_gap": gaps["sbert"],
                 "bm25_sbert_top10_overlap": overlap_a, "r5_r5b_fused_top10_overlap": overlap_b}
        r5b_rows = read_rows(Path(cfg["queries_dir"]) / model / "r5b" / f"{domain}.jsonl")
        b_cost = {"llm_calls_per_query": 1,
                  "mean_gen_s": statistics.mean(r["gen_s"] for r in r5b_rows.values()),
                  "mean_generation_tokens": statistics.mean(r["generation_tokens"] for r in r5b_rows.values()),
                  "mean_prompt_tokens": statistics.mean(r["prompt_tokens"] for r in r5b_rows.values())}
        res = {"labels": {"r6_better": int(y.sum()), "r5_better": int(((r5 > r6)).sum()), "ties": int((w == 0).sum())},
               "feature_set_B_cost": b_cost, "feature_sets": {}}
        for fs_name, cols in a["router"]["feature_sets"].items():
            X = np.column_stack([feats[c] for c in cols])
            pred, info = cv_router(X, y, w, a["router"]["folds"], a["router"]["seed"])
            res["feature_sets"][fs_name] = {"features": cols, "cv": info,
                                            **router_report(pred, r5, r6, r5b, idx, ci)}
        router[model] = res

    report = {"domain": domain, "metric": metric, "n_queries": len(qids), "bootstrap": a["bootstrap"],
              "means": tables, "primary": primary, "exploratory": exploratory, "router": router,
              "metadata": run_metadata() | {"versions": {p: version(p) for p in ("scikit-learn", "numpy")}}}
    out = Path(a["output_dir"]) / f"{domain}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
