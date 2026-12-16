"""Match BRIGHT LeetCode queries to LeetCodeDataset and run the matched reference solutions in the sandbox.

Usage (from repo root, after `source ~/research/codeqa/env.sh`; Docker must be running):
    python -m experiments.scripts.leetcode_match_and_reference

Writes <output_dir>/leetcode_matching.json and <output_dir>/reference_check.json.
No generation happens here. See experiments/protocol.md, "Generation study".
"""
import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

from experiments.src.bright_data import load_config, load_label_sets
from experiments.src.evaluation import run_metadata
from experiments.src.leetcode_match import load_leetcodedataset, match
from experiments.src.sandbox import program, run


def build_image(sb: dict) -> dict:
    subprocess.run(["docker", "build", "-q", "-t", sb["image_tag"], "-f", sb["dockerfile"], "experiments/configs"],
                   check=True, capture_output=True, text=True)
    image_id = subprocess.run(["docker", "image", "inspect", sb["image_tag"], "--format", "{{.Id}}"],
                              check=True, capture_output=True, text=True).stdout.strip()
    pkgs = subprocess.run(["docker", "run", "--rm", "--network", "none", sb["image_tag"], "python", "-c",
                           "import sys, sortedcontainers; print(sys.version.split()[0], sortedcontainers.__version__)"],
                          check=True, capture_output=True, text=True).stdout.split()
    if pkgs[1] != str(sb["pinned_packages"]["sortedcontainers"]):
        raise SystemExit(f"sortedcontainers {pkgs[1]} in image, expected {sb['pinned_packages']['sortedcontainers']}")
    return {"tag": sb["image_tag"], "image_id": image_id, "base_image": sb["base_image"],
            "python": pkgs[0], "sortedcontainers": pkgs[1]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/configs/generation.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    queries = load_label_sets(load_config(cfg["data_config"]), "leetcode")[cfg["labels"]].queries
    lcd = cfg["leetcodedataset"]
    problems = load_leetcodedataset(lcd["repo"], lcd["revision"], lcd["files"])
    matches = match({q.id: q.query for q in queries}, problems, cfg["matching"]["fuzzy_min_ratio"])

    per_query = {}
    for qid, m in sorted(matches.items(), key=lambda kv: int(kv[0])):
        if "problem_index" in m:
            p = problems[m["problem_index"]]
            m = {k: v for k, v in m.items() if k != "problem_index"} | {
                "question_id": p["question_id"], "task_id": p["task_id"], "source_file": p["source_file"]}
        per_query[qid] = m
    matched = [q for q, m in per_query.items() if m["status"] != "unmatched"]
    multi = {pid: qs for pid, qs in
             ((pid, [q for q in matched if per_query[q]["question_id"] == pid])
              for pid in {per_query[q]["question_id"] for q in matched}) if len(qs) > 1}
    matching = {
        "config": args.config, "leetcodedataset": lcd, "rule": "experiments/protocol.md, Generation study",
        "counts": {"queries": len(queries), **Counter(m["status"] for m in per_query.values()),
                   "matched": len(matched), "unmatched": len(queries) - len(matched),
                   "problems_matched_by_several_queries": len(multi)},
        "fuzzy": {q: per_query[q] for q in matched if per_query[q]["status"] == "fuzzy"},
        "unmatched": {q: m for q, m in per_query.items() if m["status"] == "unmatched"},
        "problems_matched_by_several_queries": multi,
        "per_query": per_query, "metadata": run_metadata()}
    (out_dir / "leetcode_matching.json").write_text(json.dumps(matching, indent=2) + "\n", encoding="utf-8")

    image = build_image(cfg["sandbox"])
    by_qid = {p["question_id"]: p for p in problems}
    results = {}
    for q in matched:
        p = by_qid[per_query[q]["question_id"]]
        results[q] = {"question_id": p["question_id"]} | run(cfg["sandbox"], program(p, p["completion"]))
        print(q, results[q]["status"], results[q]["seconds"], flush=True)
    failed = {q: r for q, r in results.items() if not r["passed"]}
    reference = {
        "config": args.config, "sandbox": cfg["sandbox"], "image": image,
        "counts": {"matched": len(matched), "reference_pass": len(matched) - len(failed),
                   "reference_fail_excluded": len(failed), **{f"status_{k}": v for k, v in
                                                               Counter(r["status"] for r in results.values()).items()}},
        "excluded": failed,
        "population_for_sampling": sorted((q for q in matched if results[q]["passed"]), key=int),
        "per_query": results, "metadata": run_metadata()}
    (out_dir / "reference_check.json").write_text(json.dumps(reference, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"matching": matching["counts"], "reference": reference["counts"]}, indent=2))


if __name__ == "__main__":
    main()
