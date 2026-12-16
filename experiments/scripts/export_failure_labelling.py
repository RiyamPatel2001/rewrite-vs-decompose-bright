"""Export the failure-labelling sample: readable files, blank sheets, and a separate key.

Usage (from repo root, after `source ~/research/codeqa/env.sh`):
    python -m experiments.scripts.export_failure_labelling

The export folder is what the annotator sees. The key (which methods retrieve a
gold document per sampled query) goes to key_dir and is never printed.
"""
import argparse
import hashlib
import json
from pathlib import Path

from experiments.src.bright_data import load_config, load_corpus, load_label_sets
from experiments.src.evaluation import load_run, run_metadata
from experiments.src.failure_labelling import (draw_round2, draw_sample, failure_population, first_gold_rank,
                                               label_sheet, render_query)

README = """# Failure labelling

Each file in `leetcode/` and `stackoverflow/` is one query on which retrieval with the
original query (BM25 + SBERT, fused) put no gold document in the top 10. It shows the
question, the gold documents, and the retrieved top 10 in rank order. Long texts are cut;
each cut says how many characters are shown.

For each query, choose one **primary category** (required) and optionally one
**secondary category**. Only the primary category is used for counts and agreement.
Use exactly one of these values:

{categories}

"other" needs a note. Notes are welcome for any category.

**Round 1:** label every row of `labels_round1.csv` (60 queries).
**Round 2:** only after round 1 is finished, and without looking at your round 1 labels,
label `labels_round2.csv` (20 queries, already in shuffled order).

Do not look at anything outside this folder while labelling.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/configs/failure_labelling.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    data_cfg = load_config(cfg["data_config"])
    export, key_dir = Path(cfg["export_dir"]), Path(cfg["key_dir"])
    for p in (export, key_dir):
        if p.exists() and any(p.iterdir()):
            raise SystemExit(f"{p} is not empty; refusing to overwrite an existing sample")
    domains = cfg["round2"]["domain_order"]

    queries, runs, samples, populations, docs_by_domain = {}, {}, {}, {}, {}
    for d in domains:
        label_sets = load_label_sets(data_cfg, d)
        queries[d] = {q.id: q for q in label_sets[cfg["labels"]].queries}
        runs[d] = load_run(Path(cfg["r3_run"]) / d / "run.json")[d]
        pop = failure_population(runs[d], list(queries[d].values()), cfg["top_n"])
        pq = json.loads((Path(cfg["r3_run"]) / d / "metrics.json").read_text())["metrics"][d]["label_sets"][cfg["labels"]]["per_query"]
        by_metric = sorted((q for q, m in pq.items() if m[f"Recall@{cfg['top_n']}"] == 0), key=int)
        if pop != by_metric:
            raise SystemExit(f"{d}: population from the run differs from Recall@{cfg['top_n']} == 0 in the metrics")
        populations[d] = pop
        samples[d] = draw_sample(pop, cfg["sample"]["size"], cfg["sample"]["seed"])
        corpus = load_corpus(data_cfg["dataset"], d, data_cfg["revision"])
        docs_by_domain[d] = dict(zip(corpus.ids, corpus.contents))
    round2 = draw_round2(samples, cfg["round2"]["per_domain"], cfg["round2"]["seed"], domains)

    files = {}
    for d in domains:
        (export / d).mkdir(parents=True, exist_ok=True)
        for n, qid in enumerate(samples[d], 1):
            name = f"{d}/{n:02d}_q{qid}.md"
            text = render_query(d, n, queries[d][qid], docs_by_domain[d], runs[d][qid][:cfg["top_n"]],
                                cfg["truncate_chars"])
            (export / name).write_text(text + "\n", encoding="utf-8")
            files[(d, qid)] = name
    cats = "\n".join(f"- `{c}`" for c in cfg["categories"])
    (export / "README.md").write_text(README.format(categories=cats), encoding="utf-8")
    (export / "labels_round1.csv").write_text(
        label_sheet([(d, q, files[(d, q)]) for d in domains for q in samples[d]]), encoding="utf-8")
    (export / "labels_round2.csv").write_text(
        label_sheet([(d, q, files[(d, q)]) for d, q in round2]), encoding="utf-8")
    (export / "sample.json").write_text(json.dumps({
        "rule": "see experiments/protocol.md, Failure labelling", "sample": cfg["sample"], "round2": cfg["round2"],
        "population_size": {d: len(p) for d, p in populations.items()}, "population": populations,
        "sampled_in_draw_order": samples, "round2_order": [{"domain": d, "query_id": q} for d, q in round2],
        "truncate_chars": cfg["truncate_chars"], "categories": cfg["categories"],
        "metadata": run_metadata()}, indent=2) + "\n", encoding="utf-8")

    # ---- key: method outcomes per sampled query; written, never printed ----
    manifest = {}
    for m in cfg["key_methods"]["manifests"]:
        manifest |= {e["path"]: e["sha256"] for e in json.loads(Path(m).read_text())["files"]}
    key = {"note": "Do not show to the annotator. Fused runs; rank of first gold document within top 100.",
           "metadata": run_metadata(), "methods": {}, "queries": {}}
    for group in ("primary", "exploratory_r3_fusion"):
        for name, pattern in cfg["key_methods"][group].items():
            for d in domains:
                path = Path(pattern.format(domain=d))
                sha = hashlib.sha256(path.read_bytes()).hexdigest()
                if manifest.get(str(path)) != sha:
                    raise SystemExit(f"{path}: sha256 does not match its manifest")
                key["methods"][f"{name}|{d}"] = {"group": group, "path": str(path), "sha256": sha}
                run = load_run(path)[d]
                for qid in samples[d]:
                    rank = first_gold_rank(run[qid], set(queries[d][qid].gold_ids))
                    key["queries"].setdefault(f"{d}/{qid}", {})[name] = {
                        "gold_in_top10": rank is not None and rank <= cfg["top_n"], "first_gold_rank": rank}
    key_dir.mkdir(parents=True, exist_ok=True)
    (key_dir / "method_hits.json").write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({"population_size": {d: len(p) for d, p in populations.items()},
                      "sampled": {d: len(s) for d, s in samples.items()},
                      "round2": len(round2), "export_files": len(files), "key_written": str(key_dir / "method_hits.json")}))


if __name__ == "__main__":
    main()
