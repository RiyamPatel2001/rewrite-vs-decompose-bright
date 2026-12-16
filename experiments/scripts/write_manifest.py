"""Write a SHA-256 manifest of result files that are kept on disk but not committed.

Usage (from repo root, after `source ~/research/codeqa/env.sh`):
    python -m experiments.scripts.write_manifest experiments/results/llm_retrieval \
        --pattern '**/run.json' --pattern '**/subqueries/*.json'

Writes <root>/uncommitted_files_manifest.json with path, size and sha256 per file.
"""
import argparse
import hashlib
import json
from pathlib import Path

from experiments.src.evaluation import run_metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--pattern", action="append", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    files = sorted({p for pat in args.pattern for p in root.glob(pat) if p.is_file()})
    entries = [{"path": str(p), "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
               for p in files]
    out = root / "uncommitted_files_manifest.json"
    out.write_text(json.dumps({"patterns": args.pattern, "num_files": len(entries),
                               "total_bytes": sum(e["bytes"] for e in entries),
                               "metadata": run_metadata(), "files": entries}, indent=2) + "\n", encoding="utf-8")
    print(f"{len(entries)} files, {sum(e['bytes'] for e in entries) / 1e6:.1f} MB -> {out}")


if __name__ == "__main__":
    main()
