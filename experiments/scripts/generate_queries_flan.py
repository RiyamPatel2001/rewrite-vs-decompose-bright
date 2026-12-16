"""R4: Flan-T5 query reformulation reproducing app/'s QueryReformulator.

Usage (from repo root, after `source ~/research/codeqa/env.sh`):
    python -m experiments.scripts.generate_queries_flan --identity-check
    python -m experiments.scripts.generate_queries_flan --format-check
    python -m experiments.scripts.generate_queries_flan --domain leetcode

Same prompt, query[:300], input max_length 512, output max_length 100,
num_beams=4, early_stopping=True, no sampling, same keyword fallback to
query[:200]. Differences from the original, recorded in every output: float32
instead of float16, and model and inputs on one explicit device (the original
used device_map="auto" with inputs sent to "cuda" or "cpu").
"""
import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from experiments.src.bm25 import peak_rss_gb
from experiments.src.bright_data import load_config, load_label_sets
from experiments.src.evaluation import run_metadata
from experiments.src.reformulation import config_hash, r4_parse, r4_prompt, run_items

DTYPES = {"float32": torch.float32}


class FlanReformulator:
    def __init__(self, f: dict, device: str):
        self.f, self.device = f, device
        self.tokenizer = AutoTokenizer.from_pretrained(f["model"], revision=f["revision"])
        self.model = AutoModelForSeq2SeqLM.from_pretrained(f["model"], revision=f["revision"],
                                                           dtype=DTYPES[f["dtype"]]).to(device).eval()

    def __call__(self, query: str) -> dict:
        t = time.perf_counter()
        inputs = self.tokenizer(r4_prompt(query, self.f["query_chars"]), return_tensors="pt",
                                max_length=self.f["input_max_length"], truncation=True).to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_length=self.f["output_max_length"], num_beams=self.f["num_beams"],
                                      early_stopping=self.f["early_stopping"], do_sample=self.f["do_sample"])
        ids = out[0].tolist()
        hit = len(ids) >= self.f["output_max_length"] and ids[-1] != self.tokenizer.eos_token_id
        return {"raw": self.tokenizer.decode(out[0], skip_special_tokens=True), "output_ids": ids,
                "finish_reason": "length" if hit else "stop", "prompt_tokens": int(inputs["input_ids"].shape[1]),
                "generation_tokens": len(ids) - 1,  # minus the decoder start token
                "gen_s": time.perf_counter() - t}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/configs/reformulation.yaml")
    parser.add_argument("--device", default=None, help="override flan.device (e.g. cpu)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--domain", choices=["leetcode", "stackoverflow"])
    group.add_argument("--format-check", action="store_true")
    group.add_argument("--identity-check", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    f = dict(cfg["flan"]) | ({"device": args.device} if args.device else {})
    torch.manual_seed(0)
    reformulate = FlanReformulator(f, f["device"])
    meta = run_metadata() | {"versions": {p: version(p) for p in ("torch", "transformers")}}
    out_root = Path(cfg["output_dir"]) / "flan-t5-base" / "r4"
    out_root.mkdir(parents=True, exist_ok=True)

    if args.identity_check:
        data_cfg = load_config(cfg["data_config"])
        queries = load_label_sets(data_cfg, "leetcode")["main"].queries[:f["identity_check_queries"]]
        runs = [[reformulate(q.query) for q in queries] for _ in range(2)]
        diffs = [q.id for q, a, b in zip(queries, *runs) if a["output_ids"] != b["output_ids"]]
        report = {"flan": f, "metadata": meta, "domain": "leetcode", "query_ids": [q.id for q in queries],
                  "identical": not diffs, "differing_query_ids": diffs,
                  "outputs": [{"id": q.id, "run1": a["raw"], "run2": b["raw"]} for q, a, b in zip(queries, *runs)]}
        out = out_root / f"identity_check_{f['device']}.json"
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"device": f["device"], "queries": len(queries), "identical": not diffs,
                          "differing_query_ids": diffs}))
        print(f"Saved: {out}")
        return

    if args.format_check:
        results = []
        for i, question in enumerate(cfg["format_check_questions"]):
            g = reformulate(question)
            queries, fell_back, _ = r4_parse(g["raw"], question, f["fallback_chars"])
            results.append({"question": i, "raw": g["raw"], "queries": queries, "fallback": fell_back,
                            "finish_reason": g["finish_reason"], "generation_tokens": g["generation_tokens"]})
            print(f"\n=== Q{i} r4 | finish={g['finish_reason']} tokens={g['generation_tokens']} fallback={fell_back}"
                  f"\n--- raw:\n{g['raw']}\n--- used query:\n  [{len(queries[0].split())} words] {queries[0]}")
        out = Path(cfg["output_dir"]) / "format_check" / "flan-t5-base.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"flan": f, "metadata": meta, "results": results}, indent=2, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        print(f"\nSaved: {out}")
        return

    data_cfg = load_config(cfg["data_config"])
    label_sets = load_label_sets(data_cfg, args.domain)
    queries = label_sets["main"].queries
    assert len(queries) == data_cfg["domains"][args.domain]["expected_queries"]
    settings = {"method": "r4", "flan": f, "domain": args.domain, "data_revision": data_cfg["revision"],
                "short_output_words": cfg["short_output_words"]}
    header = {"config_hash": config_hash(settings), "settings": settings, "queries_source": label_sets["main"].source,
              "metadata": meta}
    path = out_root / f"{args.domain}.jsonl"
    t = time.perf_counter()
    rows = run_items(path, header, [(q.id, q.query, "original") for q in queries], reformulate,
                     lambda raw, text: r4_parse(raw, text, f["fallback_chars"]), cfg["short_output_words"])
    print(json.dumps({"method": "r4", "domain": args.domain, "rows": len(rows), "s": round(time.perf_counter() - t, 1),
                      "fallbacks": sum(r["fallback"] for r in rows), "hit_token_limit": sum(r["hit_token_limit"] for r in rows),
                      "short_queries": sum(sum(r["short"]) for r in rows), "peak_rss_gb": peak_rss_gb()}))
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
