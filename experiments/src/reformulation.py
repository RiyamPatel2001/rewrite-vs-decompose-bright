"""Query generation for R4-R7: parsing, flags and resumable saving (experiments/protocol.md).

Parsing (protocol + clarifications 2, 3, 7): lines are whitespace-trimmed; blank
lines are dropped; one leading list marker is removed per line only when
followed by whitespace. Nothing else in the text is changed. "single" joins all
remaining lines with a space; "multi" keeps the first 3. No lines -> fall back
to the input of the step.
"""
import hashlib
import json
import re
from collections.abc import Callable, Iterable
from pathlib import Path

NUMBERING = re.compile(r"^\s*(\d+[.):]|[-*•])\s+")
THINK_TAGS = ("<think>", "</think>")
MAX_SUB_QUERIES = 3


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def config_hash(obj: dict) -> str:
    return sha256_text(json.dumps(obj, sort_keys=True, ensure_ascii=False))


def strip_marker(line: str) -> str:
    return NUMBERING.sub("", line, count=1)


def output_lines(raw: str) -> list[str]:
    lines = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        line = strip_marker(line).strip()
        if line:  # a line that was only a marker counts as blank
            lines.append(line)
    return lines


def parse(raw: str, mode: str, fallback_text: str) -> tuple[list[str], bool, int]:
    """Return (queries, fell_back, number of non-blank lines before any cut)."""
    lines = output_lines(raw)
    if not lines:
        return [fallback_text], True, 0
    if mode == "single":
        return [" ".join(lines)], False, len(lines)
    if mode == "multi":
        return lines[:MAX_SUB_QUERIES], False, len(lines)
    raise ValueError(f"unknown parse mode {mode!r}")


def is_short(text: str, min_words: int) -> bool:
    return len(text.split()) < min_words


def read_rows(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["id"]] = row
    return rows


def run_items(path: Path, header: dict, items: Iterable[tuple[str, str, str]],
              generate: Callable[[str], dict], parse_fn: Callable[[str, str], tuple[list[str], bool, int]],
              min_words: int,
              log: Callable[[str], None] = print) -> list[dict]:
    """Generate one row per (id, input_text, input_source), resuming from `path`.

    header must contain "config_hash"; it is written to <path>.config.json and
    must match on resume. A saved row is reused only if its input hash matches.
    generate(input_text) returns {"raw", "finish_reason", ...extra fields};
    parse_fn(raw, input_text) returns (queries, fell_back, num_lines_raw).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    header_path = path.with_suffix(".config.json")
    if header_path.exists():
        saved = json.loads(header_path.read_text(encoding="utf-8"))
        if saved["config_hash"] != header["config_hash"]:
            raise ValueError(f"{header_path}: config differs from the saved run; refusing to mix outputs")
    else:
        header_path.write_text(json.dumps(header, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    done = read_rows(path)
    items = list(items)
    out, new = [], 0
    with path.open("a", encoding="utf-8") as f:
        for i, (qid, text, source) in enumerate(items):
            in_sha = sha256_text(text)
            if qid in done:
                if done[qid]["input_sha256"] != in_sha:
                    raise ValueError(f"{path}: saved row {qid} was made from a different input")
                out.append(done[qid])
                continue
            g = generate(text)
            queries, fell_back, n_lines = parse_fn(g["raw"], text)
            row = {"id": qid, "input_source": source, "input_sha256": in_sha, **g,
                   "queries": queries, "fallback": fell_back, "num_lines_raw": n_lines,
                   "short": [is_short(q, min_words) for q in queries],
                   "hit_token_limit": g["finish_reason"] == "length",
                   "think_tag_seen": any(t in g["raw"] for t in THINK_TAGS)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            out.append(row)
            new += 1
            if new % 10 == 0 or i == len(items) - 1:
                log(f"  {i + 1}/{len(items)} done ({new} generated this session)")
    return out


# ---------- Qwen via mlx-lm ----------

def render_prompt(tokenizer, template: str, prompt: str, query: str) -> list[int]:
    messages = [{"role": "user", "content": template.format(prompt=prompt, query=query)}]
    return list(tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False))


def mlx_generate(model, tokenizer, prompt_ids: list[int], max_tokens: int) -> dict:
    import time

    from mlx_lm import stream_generate

    t = time.perf_counter()
    text, last = "", None
    for resp in stream_generate(model, tokenizer, prompt_ids, max_tokens=max_tokens):  # greedy (default sampler)
        text += resp.text
        last = resp
    return {"raw": text, "finish_reason": last.finish_reason, "prompt_tokens": last.prompt_tokens,
            "generation_tokens": last.generation_tokens, "gen_s": time.perf_counter() - t}


# ---------- R4: Flan-T5 as in app/featurization/feature_pipeline_bright.py ----------

# Byte-for-byte copy of the f-string in QueryReformulator.reformulate_query, with
# {query[:300]} written as {q}. A test checks it against the app source.
R4_TEMPLATE = ("Extract the main question from this problem statement, \n"
               "ignoring examples, constraints, and output format details:\n"
               "\n"
               "Problem: {q}\n"
               "\n"
               "Main question:")
R4_KEYWORDS = ('what', 'how', 'find', 'return', 'calculate', 'given')


def r4_prompt(query: str, query_chars: int = 300) -> str:
    return R4_TEMPLATE.format(q=query[:query_chars])


def r4_needs_fallback(reformulated: str) -> bool:
    # Same test as the original: length < 10, or none of the keywords as a substring.
    return len(reformulated) < 10 or not any(word in reformulated.lower() for word in R4_KEYWORDS)


def r4_parse(raw: str, query: str, fallback_chars: int = 200) -> tuple[list[str], bool, int]:
    # The original uses the decoded text as is, or query[:200] when the check fails.
    if r4_needs_fallback(raw):
        return [query[:fallback_chars]], True, len(raw.splitlines())
    return [raw], False, len(raw.splitlines())
