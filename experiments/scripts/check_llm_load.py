"""Load check for one local LLM, run before it is used for anything.

Usage (from repo root, after `source ~/research/codeqa/env.sh`), one model per process:
    python -m experiments.scripts.check_llm_load --model qwen3.5-4b

Checks, stopping at the first failure:
  1. loads with mlx-lm (strict weight matching) as the text-only qwen3_5 model
  2. tokenizer gives the same ids as the upstream tokenizer on sample strings
  3. enable_thinking=False produces no reasoning text
  4. greedy output is identical across two runs
and reports tokens/s and peak memory. The prompt is made up, not a BRIGHT query.
Writes <output_dir>/<model>.json.
"""
import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm import load, stream_generate
from transformers import AutoTokenizer

from experiments.src.bm25 import peak_rss_gb
from experiments.src.bright_data import load_config
from experiments.src.evaluation import run_metadata

PROMPT = ("Write a Python function that returns the second largest distinct value in a list of "
          "integers, or None if there is no such value. Reply with only the code.")
SAMPLE_STRINGS = [
    "The quick brown fox jumps over the lazy dog.",
    "def f(xs):\n\treturn sorted(set(xs))[-2] if len(set(xs)) > 1 else None\n",
    "    indented line with trailing spaces   \n\n\nand blank lines",
    "SELECT name, COUNT(*) FROM t GROUP BY name HAVING COUNT(*) > 1;",
    "Numbers: 3.14159, 1e-9, 0x1F, 1,000,000 and -42",
    "Unicode: naïve café, 日本語のテキスト, 中文字符, emoji 🚀🔥, ∑ᵢ xᵢ²",
    "Special-looking text: <|im_start|>user <think>hmm</think> <|im_end|>",
    "",
]
MESSAGES = [{"role": "user", "content": PROMPT}]


def check(cond: bool, what: str, report: dict) -> None:
    report["checks"][what] = bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {what}", flush=True)
    if not cond:
        raise SystemExit(f"FAILED: {what}")


def generate_once(model, tokenizer, prompt_ids: list[int], max_tokens: int) -> dict:
    tokens, text, last = [], "", None
    for resp in stream_generate(model, tokenizer, prompt_ids, max_tokens=max_tokens):  # default sampler: greedy
        tokens.append(resp.token)
        text += resp.text
        last = resp
    return {"tokens": tokens, "text": text, "finish_reason": last.finish_reason,
            "prompt_tokens": last.prompt_tokens, "prompt_tps": last.prompt_tps,
            "generation_tokens": last.generation_tokens, "generation_tps": last.generation_tps,
            "peak_memory_gb": last.peak_memory}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", default="experiments/configs/llm.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    m, gen = cfg["models"][args.model], cfg["generation"]
    max_tokens = cfg["load_check"]["max_tokens"]
    report = {"model": args.model, "model_config": m, "prompt": PROMPT, "checks": {}}
    mx.random.seed(gen["seed"])

    # 1. text-only load
    t = time.perf_counter()
    model, tokenizer, model_cfg = load(m["repo"], revision=m["revision"], return_config=True)
    load_s = time.perf_counter() - t
    params = dict(tree_flatten(model.parameters()))
    report["load"] = {"load_s": load_s, "model_class": f"{type(model).__module__}.{type(model).__name__}",
                      "num_parameter_arrays": len(params), "peak_memory_gb_after_load": mx.get_peak_memory() / 1e9,
                      "quantization": model_cfg.get("quantization", {}).get("bits")}
    print(json.dumps(report["load"]), flush=True)
    check(type(model).__module__ == "mlx_lm.models.qwen3_5", "mlx-lm qwen3_5 model class (strict load)", report)
    check(not any("vision" in k or "visual" in k for k in params), "no vision weights in loaded model", report)

    # 2. tokenizer matches upstream
    upstream = AutoTokenizer.from_pretrained(m["upstream_repo"], revision=m["upstream_revision"])
    mismatched = [s for s in SAMPLE_STRINGS
                  if tokenizer.encode(s, add_special_tokens=False) != upstream.encode(s, add_special_tokens=False)]
    report["tokenizer"] = {"sample_strings": len(SAMPLE_STRINGS), "mismatched": mismatched,
                           "vocab_size": len(tokenizer.get_vocab()), "upstream_vocab_size": len(upstream.get_vocab()),
                           "eos_token_ids": sorted(tokenizer.eos_token_ids)}
    check(not mismatched, "same token ids as upstream on sample strings", report)
    check(tokenizer.get_vocab() == upstream.get_vocab(), "same vocabulary (incl. added tokens) as upstream", report)
    ours_prompt = tokenizer.apply_chat_template(MESSAGES, add_generation_prompt=True, enable_thinking=False)
    up_prompt = upstream.apply_chat_template(MESSAGES, add_generation_prompt=True, enable_thinking=False,
                                             tokenize=True, return_dict=False)
    check(list(ours_prompt) == list(up_prompt), "same chat-template prompt ids as upstream", report)

    # 3. thinking off
    rendered = tokenizer.decode(ours_prompt)
    report["prompt_rendered_tail"] = rendered[-80:]
    check(rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"), "prompt ends with empty think block", report)
    runs = [generate_once(model, tokenizer, list(ours_prompt), max_tokens) for _ in range(2)]
    think_ids = {tokenizer.convert_tokens_to_ids(x) for x in ("<think>", "</think>")}
    first = runs[0]
    check("<think>" not in first["text"] and "</think>" not in first["text"]
          and not think_ids & set(first["tokens"]), "no reasoning text or think tags in output", report)

    # 4. determinism
    check(runs[0]["tokens"] == runs[1]["tokens"], "greedy output identical across two runs", report)

    report["generation"] = [{k: v for k, v in r.items() if k != "tokens"} for r in runs]
    report["peak_memory_gb"] = mx.get_peak_memory() / 1e9
    report["peak_rss_gb"] = peak_rss_gb()
    report["metadata"] = run_metadata() | {"versions": {p: version(p) for p in ("mlx", "mlx-lm", "transformers")}}
    out = Path(cfg["load_check"]["output_dir"]) / f"{args.model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("generation", "peak_memory_gb", "peak_rss_gb")}, indent=2, ensure_ascii=False))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
