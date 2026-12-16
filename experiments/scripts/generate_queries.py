"""Generate R5, R5b, R6 and R7 query texts with a local Qwen model (mlx-lm).

Usage (from repo root, after `source ~/research/codeqa/env.sh`):
    python -m experiments.scripts.generate_queries --model qwen3.5-4b --format-check
    python -m experiments.scripts.generate_queries --model qwen3.5-4b --domain leetcode

Input is the query field only (the loader never reads `reasoning`). Each query is
generated on its own, greedy, thinking off. Rows are appended to
<output_dir>/<model>/<method>/<domain>.jsonl and resumed on restart. R7 reads the
saved R5 queries of the same model and domain. The format check uses the made-up
questions in the config and writes <output_dir>/format_check/<model>.json.
"""
import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
from mlx_lm import load

from experiments.src.bm25 import peak_rss_gb
from experiments.src.bright_data import load_config, load_label_sets
from experiments.src.evaluation import run_metadata
from experiments.src.reformulation import (config_hash, mlx_generate, parse, read_rows, render_prompt,
                                           run_items, sha256_text)

METHOD_ORDER = ("r5", "r5b", "r6", "r7")


def method_spec(cfg: dict, method: str) -> dict:
    spec = dict(cfg["qwen"]["methods"][method])
    if "prompt_from" in spec:
        spec["prompt"] = cfg["qwen"]["methods"][spec.pop("prompt_from")]["prompt"]
    return spec


def items_for(method: str, spec: dict, queries, out_root: Path, domain: str) -> tuple[list, dict]:
    if spec["input"] == "original":
        return [(q.id, q.query, "original") for q in queries], {}
    r5_path = out_root / "r5" / f"{domain}.jsonl"
    r5 = read_rows(r5_path)
    if set(r5) != {q.id for q in queries}:
        raise ValueError(f"{r5_path} is incomplete; generate r5 first")
    items = []
    for q in queries:
        row = r5[q.id]
        if row["fallback"]:  # empty R5 output -> R7 starts from the original query
            items.append((q.id, q.query, "original (r5 empty)"))
        else:
            items.append((q.id, row["queries"][0], "r5"))
    return items, {"r5_file": str(r5_path), "r5_file_sha256": sha256_text(r5_path.read_text(encoding="utf-8"))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", default="experiments/configs/reformulation.yaml")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--domain", choices=["leetcode", "stackoverflow"])
    group.add_argument("--format-check", action="store_true")
    parser.add_argument("--methods", nargs="+", default=list(METHOD_ORDER), choices=METHOD_ORDER)
    args = parser.parse_args()
    cfg = load_config(args.config)
    llm_cfg = load_config(cfg["llm_config"])
    m = llm_cfg["models"][args.model]
    q_cfg, min_words = cfg["qwen"], cfg["short_output_words"]
    mx.random.seed(llm_cfg["generation"]["seed"])

    model, tokenizer = load(m["repo"], revision=m["revision"])
    gen_fn = lambda prompt: (lambda text: mlx_generate(  # noqa: E731
        model, tokenizer, render_prompt(tokenizer, q_cfg["message_template"], prompt, text), q_cfg["max_new_tokens"]))
    versions = {p: version(p) for p in ("mlx", "mlx-lm", "transformers")}
    base = {"model": args.model, "model_repo": m["repo"], "model_revision": m["revision"],
            "max_new_tokens": q_cfg["max_new_tokens"], "message_template": q_cfg["message_template"],
            "enable_thinking": False, "sampler": "greedy", "short_output_words": min_words}

    if args.format_check:
        report = {"config": base, "metadata": run_metadata() | {"versions": versions}, "results": []}
        for i, question in enumerate(cfg["format_check_questions"]):
            r5_query = None
            for method in METHOD_ORDER:
                spec = method_spec(cfg, method)
                text = question if spec["input"] == "original" else r5_query
                g = gen_fn(spec["prompt"])(text)
                queries, fell_back, n_lines = parse(g["raw"], spec["parse"], text)
                if method == "r5":
                    r5_query = queries[0]
                report["results"].append({"question": i, "method": method, "input": text, "raw": g["raw"],
                                          "queries": queries, "fallback": fell_back, "num_lines_raw": n_lines,
                                          "finish_reason": g["finish_reason"],
                                          "generation_tokens": g["generation_tokens"]})
                print(f"\n=== Q{i} {method} | finish={g['finish_reason']} tokens={g['generation_tokens']} "
                      f"lines={n_lines} fallback={fell_back}\n--- raw:\n{g['raw']}\n--- parsed:", flush=True)
                for qtext in queries:
                    print(f"  [{len(qtext.split())} words] {qtext}")
        out = Path(cfg["output_dir"]) / "format_check" / f"{args.model}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nSaved: {out}")
        return

    data_cfg = load_config(cfg["data_config"])
    label_sets = load_label_sets(data_cfg, args.domain)  # checks gold totals; queries carry no reasoning
    queries = label_sets["main"].queries
    assert len(queries) == data_cfg["domains"][args.domain]["expected_queries"]
    out_root = Path(cfg["output_dir"]) / args.model
    for method in [mt for mt in METHOD_ORDER if mt in args.methods]:
        spec = method_spec(cfg, method)
        items, input_info = items_for(method, spec, queries, out_root, args.domain)
        settings = base | {"method": method, "prompt": spec["prompt"], "parse": spec["parse"], "input": spec["input"],
                           "domain": args.domain, "data_revision": data_cfg["revision"]}
        header = {"config_hash": config_hash(settings), "settings": settings, "inputs": input_info,
                  "queries_source": label_sets["main"].source,
                  "metadata": run_metadata() | {"versions": versions}}
        path = out_root / method / f"{args.domain}.jsonl"
        print(f"[{args.domain}] {method}: {len(items)} queries -> {path}", flush=True)
        t = time.perf_counter()
        parse_fn = lambda raw, text, mode=spec["parse"]: parse(raw, mode, text)  # noqa: E731
        rows = run_items(path, header, items, gen_fn(spec["prompt"]), parse_fn, min_words)
        print(json.dumps({"method": method, "rows": len(rows), "s": round(time.perf_counter() - t, 1),
                          "fallbacks": sum(r["fallback"] for r in rows),
                          "hit_token_limit": sum(r["hit_token_limit"] for r in rows),
                          "short_queries": sum(sum(r["short"]) for r in rows),
                          "peak_memory_gb": mx.get_peak_memory() / 1e9, "peak_rss_gb": peak_rss_gb()}), flush=True)


if __name__ == "__main__":
    main()
