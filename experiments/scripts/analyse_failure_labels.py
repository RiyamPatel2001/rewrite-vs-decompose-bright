"""Validate failure labels, compute agreement and counts, then (separately) per-category method outcomes.

Usage (from repo root, after `source ~/research/codeqa/env.sh`):
    python -m experiments.scripts.analyse_failure_labels agreement
    python -m experiments.scripts.analyse_failure_labels key      # only after `agreement` has been written

See experiments/protocol.md, "Failure labelling" and its amendment. Run A (LLM, all 60) is
labels/labels_round1.csv; the author's 20 are labels/labels_round2.csv. Labels are never edited.
The key stage reports aggregates per primary category only, never per query.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

from sklearn.metrics import cohen_kappa_score, confusion_matrix

from experiments.src.bright_data import load_config
from experiments.src.evaluation import run_metadata
from experiments.src.failure_labelling import SHEET_COLUMNS

BASE = Path("experiments/results/failure_labelling")
LABELS, OUT = BASE / "labels", BASE / "analysis"


def expected_rows(sample: dict) -> dict[str, list[tuple[str, str, str, str]]]:
    files = {(d, q): f"{d}/{n:02d}_q{q}.md"
             for d, qs in sample["sampled_in_draw_order"].items() for n, q in enumerate(qs, 1)}
    r1 = [(d, q) for d in sample["round2"]["domain_order"] for q in sample["sampled_in_draw_order"][d]]
    r2 = [(e["domain"], e["query_id"]) for e in sample["round2_order"]]
    return {name: [(str(i), d, q, files[(d, q)]) for i, (d, q) in enumerate(rows, 1)]
            for name, rows in (("labels_round1.csv", r1), ("labels_round2.csv", r2))}


def read_sheet(path: Path, expected: list[tuple], categories: list[str]) -> tuple[list[dict], list[str]]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header, rows = reader.fieldnames, list(reader)
    errors = [] if header == SHEET_COLUMNS else [f"header {header} != {SHEET_COLUMNS}"]
    if len(rows) != len(expected):
        errors.append(f"{len(rows)} rows, expected {len(expected)}")
    for r, e in zip(rows, expected):
        where = f"row {r.get('order')}"
        if tuple(r.get(c) for c in SHEET_COLUMNS[:4]) != e:
            errors.append(f"{where}: identity {tuple(r.get(c) for c in SHEET_COLUMNS[:4])} != {e}")
        if r["primary_category"] not in categories:
            errors.append(f"{where}: primary category {r['primary_category']!r} not allowed")
        if r["secondary_category"] and r["secondary_category"] not in categories:
            errors.append(f"{where}: secondary category {r['secondary_category']!r} not allowed")
        if "other" in (r["primary_category"], r["secondary_category"]) and not (r["note"] or "").strip():
            errors.append(f"{where}: 'other' without a note")
    return rows, errors


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def agreement_stats(a: list[str], b: list[str], categories: list[str]) -> dict:
    agree = sum(x == y for x, y in zip(a, b, strict=True))
    return {"n": len(a), "agree": agree, "percent_agreement": agree / len(a),
            "cohen_kappa": float(cohen_kappa_score(a, b, labels=categories))}


def method_hits(key_queries: dict, qids: list[str], methods: list[str]) -> dict:
    return {"n": len(qids), "methods": {m: {
        "gold_in_top10": sum(key_queries[q][m]["gold_in_top10"] for q in qids),
        "gold_in_top100": sum(key_queries[q][m]["first_gold_rank"] is not None for q in qids)}
        for m in methods}}


def agreement(cfg: dict) -> dict:
    cats = cfg["categories"]
    runs = json.loads((LABELS / "runs.json").read_text())
    sample = json.loads((BASE / "export" / "sample.json").read_text())
    expected = expected_rows(sample)
    sheets, validation = {}, {}
    for name in ("labels_round1.csv", "labels_round2.csv"):
        path = LABELS / name
        if sha256(path) != runs["files"][name]["sha256"]:
            raise SystemExit(f"{path}: sha256 differs from runs.json")
        sheets[name], errors = read_sheet(path, expected[name], cats)
        validation[name] = {"rows": len(sheets[name]), "errors": errors}
    if any(v["errors"] for v in validation.values()):
        print(json.dumps(validation, indent=2))
        raise SystemExit("validation failed; labels are not edited")

    run_a = {(r["domain"], r["query_id"]): r["primary_category"] for r in sheets["labels_round1.csv"]}
    pairs = [(r["domain"], run_a[(r["domain"], r["query_id"])], r["primary_category"])
             for r in sheets["labels_round2.csv"]]

    agree = lambda ps: agreement_stats([p[1] for p in ps], [p[2] for p in ps], cats)
    domains = sample["round2"]["domain_order"]
    count = lambda rows, d=None: {c: sum(r["primary_category"] == c and d in (None, r["domain"]) for r in rows)
                                  for c in cats}
    return {
        "config": "experiments/configs/failure_labelling.yaml", "runs": runs, "validation": validation,
        "agreement_author_vs_run_a": {
            "primary_category": {"all": agree(pairs), **{d: agree([p for p in pairs if p[0] == d]) for d in domains}},
            "confusion_matrix": {"rows": "run A", "columns": "author", "labels": cats,
                                 "matrix": confusion_matrix([p[1] for p in pairs], [p[2] for p in pairs],
                                                            labels=cats).tolist()}},
        "primary_category_counts": {
            "run_a_60": {"all": count(sheets["labels_round1.csv"]),
                         **{d: count(sheets["labels_round1.csv"], d) for d in domains}},
            "run_a_on_author_20": {c: sum(p[1] == c for p in pairs) for c in cats},
            "author_20": {"all": count(sheets["labels_round2.csv"]),
                          **{d: count(sheets["labels_round2.csv"], d) for d in domains}}},
        "metadata": run_metadata(),
    }


def key_aggregates(cfg: dict) -> dict:
    if not (OUT / "agreement.json").exists():
        raise SystemExit("run `agreement` first; the key is opened only after agreement is computed")
    key_path = BASE / "key" / "method_hits.json"
    manifest = json.loads((BASE / "key" / "uncommitted_files_manifest.json").read_text())
    if {e["path"]: e["sha256"] for e in manifest["files"]}.get(str(key_path)) != sha256(key_path):
        raise SystemExit(f"{key_path}: sha256 does not match its manifest")
    key = json.loads(key_path.read_text())
    cats = cfg["categories"]
    with (LABELS / "labels_round1.csv").open(newline="", encoding="utf-8") as f:
        labels = {f"{r['domain']}/{r['query_id']}": r["primary_category"] for r in csv.DictReader(f)}
    methods = list(dict.fromkeys(k.split("|")[0] for k in key["methods"]))
    domains = cfg["round2"]["domain_order"]

    agg = lambda qids: method_hits(key["queries"], qids, methods)
    by_cat = {c: {"all": agg([q for q, l in labels.items() if l == c]),
                  **{d: agg([q for q, l in labels.items() if l == c and q.startswith(d + "/")]) for d in domains}}
              for c in cats}
    return {"labels": "run A primary category (labels/labels_round1.csv, 60 queries)",
            "key": {"path": str(key_path), "sha256": sha256(key_path)},
            "method_groups": {m: key["methods"][f"{m}|{domains[0]}"]["group"] for m in methods},
            "note": "Counts of sampled queries (all R3 top-10 failures) where the method puts a gold document "
                    "in its fused top 10 / top 100. Exploratory.",
            "per_primary_category": by_cat, "all_60": agg(list(labels)), "metadata": run_metadata()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["agreement", "key"])
    parser.add_argument("--config", default="experiments/configs/failure_labelling.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    OUT.mkdir(parents=True, exist_ok=True)
    result = agreement(cfg) if args.stage == "agreement" else key_aggregates(cfg)
    out = OUT / ("agreement.json" if args.stage == "agreement" else "key_per_category.json")
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
