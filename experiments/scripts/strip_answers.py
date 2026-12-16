"""Strip prompt and document text from generation answer files, for redistribution.

Usage:
    python -m experiments.scripts.strip_answers SOURCE.jsonl DEST.jsonl

Keeps the query id, condition, model answer and outcome fields, plus document ids and token counts
(no document text). Removes the full prompt ("messages", which contains the BRIGHT query, the documents
and, for LeetCode, the starter code) and "doc_texts". Unknown fields stop the script, so nothing is
copied without being classified first.
"""
import json
import sys
from pathlib import Path

KEEP = ["domain", "query_id", "condition", "answer", "truncated", "finish_reason", "generation_tokens",
        "prompt_tokens", "gen_s", "doc_ids", "gold_dropped", "doc_truncated", "doc_tokens", "settings_sha256"]
DROP = {"messages", "doc_texts"}


def strip_row(row: dict) -> dict:
    unknown = set(row) - set(KEEP) - DROP
    if unknown:
        raise SystemExit(f"unclassified fields {sorted(unknown)}; add them to KEEP or DROP first")
    return {k: row[k] for k in KEEP if k in row}


def main(src: str, dest: str) -> int:
    rows = [json.loads(line) for line in Path(src).read_text(encoding="utf-8").splitlines() if line.strip()]
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(strip_row(r), ensure_ascii=False) + "\n")
    print(f"{src} -> {dest}: {len(rows)} rows; removed {sorted(DROP)}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
