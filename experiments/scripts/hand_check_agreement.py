"""Author vs judge agreement on the 30 hand-checked StackOverflow answers (experiments/protocol.md, Hand check).

Usage (from repo root): python -m experiments.scripts.hand_check_agreement [--out-dir experiments/results/generation]

Validates the sheet first (30 rows, verdicts exactly CORRECT or INCORRECT) and opens the key only if it passes.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

from sklearn.metrics import confusion_matrix

from experiments.scripts.analyse_failure_labels import agreement_stats
from experiments.src.evaluation import run_metadata

VERDICTS = ["CORRECT", "INCORRECT"]


def validate(rows: list[dict], header: list[str] | None) -> list[str]:
    errors = [] if header == ["order", "item_file", "verdict", "note"] else [f"header {header}"]
    if len(rows) != 30:
        errors.append(f"{len(rows)} rows, expected 30")
    for i, r in enumerate(rows, 1):
        if r.get("order") != str(i) or r.get("item_file") != f"items/{i:02d}.md":
            errors.append(f"item {i}: order or item_file changed")
        if r.get("verdict") not in VERDICTS:
            errors.append(f"item {i}: verdict {r.get('verdict')!r}")
    return errors


def table(author: list[str], judge: list[str]) -> dict:
    return {"rows": "author", "columns": "judge", "labels": VERDICTS,
            "matrix": confusion_matrix(author, judge, labels=VERDICTS).tolist()}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="experiments/results/generation")
    out = Path(p.parse_args().out_dir)
    with (out / "hand_check" / "sheet.csv").open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header, rows = reader.fieldnames, list(reader)
    errors = validate(rows, header)
    if errors:
        print("\n".join(errors))
        return 1
    key = {k["order"]: k for k in json.loads((out / "hand_check_key" / "key.json").read_text())["items"]}
    pairs = [(key[i]["condition"], r["verdict"], key[i]["judge_verdict"]) for i, r in enumerate(rows, 1)]
    if any(j not in VERDICTS for _, _, j in pairs):
        raise SystemExit("a judge verdict in the key is not CORRECT/INCORRECT")

    def block(ps):
        a, j = [p[1] for p in ps], [p[2] for p in ps]
        return agreement_stats(a, j, VERDICTS) | {"table": table(a, j)}

    result = {"all": block(pairs), **{c: block([p for p in pairs if p[0] == c]) for c in ("A", "B", "C")},
              "note": "Cohen's kappa is undefined (NaN) when chance agreement is 1, i.e. both raters "
                      "give one and the same verdict to every item in the block.",
              "metadata": run_metadata()}
    (out / "hand_check_agreement.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "metadata"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
