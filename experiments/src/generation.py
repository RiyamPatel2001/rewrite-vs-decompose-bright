"""Generation study: prompts, document truncation, code extraction, verdict parsing, sampling, scoring rules
and statistics (experiments/protocol.md, "Generation study"). Model and Docker calls live in the script."""
import logging
import re
import string
import sys
from collections.abc import Callable, Sequence

import numpy as np

from experiments.src.analysis import bootstrap_indices, paired_diff

CONDITIONS = ("A", "B", "C")
DOCS_PER_CONDITION = 5
DOC_MAX_TOKENS = 1200
TRUNCATION_LINE = "[document truncated]"

# Exact strings from experiments/protocol.md (a test checks they appear there verbatim).
SYSTEM = ("You are a helpful programming assistant. Answer the user's question. "
          "Any documents provided may or may not be relevant to the question.")
LEETCODE_SUFFIX = ("\n\nWrite a Python 3 solution using this starter code:\n```python\n{starter_code}\n```\n"
                   "Give the complete solution in one ```python code block.")
JUDGE_SYSTEM = "You grade answers to programming questions."
JUDGE_USER = ("Question:\n{question}\n\nReference answer:\n{gold_answer}\n\nCandidate answer:\n{answer}\n\n"
              "Does the candidate answer correctly answer the question, consistent with the reference answer? "
              "It may differ from the reference in wording or approach. Reply with exactly one word: "
              "CORRECT or INCORRECT.")
CODE_INFO_STRINGS = ("python", "py", "python3", "")


# ---------- sampling ----------

def draw_samples(populations: dict[str, list[str]], size: int = 50, seed: int = 0) -> dict[str, list[str]]:
    """Per domain: population ordered by integer id, fresh default_rng(seed).choice; ids in draw order."""
    out = {}
    for d, pop in populations.items():
        pop = sorted(pop, key=int)
        picks = np.random.default_rng(seed).choice(len(pop), size=min(size, len(pop)), replace=False)
        out[d] = [pop[i] for i in picks]
    return out


def hand_check_items(so_sample: list[str], per_condition: int = 10, seed: int = 1) -> list[tuple[str, str]]:
    """One generator: choice over the StackOverflow sample for A, then B, then C; then a permutation."""
    rng = np.random.default_rng(seed)
    chosen = []
    for c in CONDITIONS:
        chosen += [(c, so_sample[i]) for i in rng.choice(len(so_sample), size=per_condition, replace=False)]
    return [chosen[i] for i in rng.permutation(len(chosen))]


def judge_order(n: int, seed: int = 0) -> list[int]:
    return [int(i) for i in np.random.default_rng(seed).permutation(n)]


# ---------- documents and prompts ----------

def truncate_doc(text: str, encode: Callable[[str], list[int]], decode: Callable[[list[int]], str],
                 max_tokens: int = DOC_MAX_TOKENS) -> tuple[str, bool, int]:
    """(text as shown, truncated?, original token count). A cut document ends with the truncation line."""
    ids = encode(text)
    if len(ids) <= max_tokens:
        return text, False, len(ids)
    return decode(ids[:max_tokens]) + "\n" + TRUNCATION_LINE, True, len(ids)


def condition_doc_ids(condition: str, r3_ranking: Sequence[str], gold_ids: Sequence[str]) -> tuple[list[str], int]:
    """(document ids in prompt order, number of gold documents dropped by the cap)."""
    if condition == "A":
        return [], 0
    if condition == "B":
        return list(r3_ranking[:DOCS_PER_CONDITION]), 0
    if condition == "C":
        return list(gold_ids[:DOCS_PER_CONDITION]), max(0, len(gold_ids) - DOCS_PER_CONDITION)
    raise ValueError(condition)


def user_message(query: str, docs: Sequence[str], starter_code: str | None = None) -> str:
    if docs:
        body = "Documents:\n\n" + "\n\n".join(f"[{k}]\n{d}" for k, d in enumerate(docs, 1)) + f"\n\nQuestion:\n{query}"
    else:
        body = f"Question:\n{query}"
    if starter_code is not None:
        body += LEETCODE_SUFFIX.format(starter_code=starter_code)
    return body


def answer_messages(query: str, docs: Sequence[str], starter_code: str | None = None) -> list[dict]:
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_message(query, docs, starter_code)}]


def judge_messages(question: str, gold_answer: str, answer: str) -> list[dict]:
    return [{"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": JUDGE_USER.format(question=question, gold_answer=gold_answer, answer=answer)}]


# ---------- scoring ----------

_FENCE = re.compile(r"^[ \t]*(`{3,})[ \t]*([^\n`]*)\n(.*?)^[ \t]*\1[ \t]*$", re.M | re.S)


def extract_code(answer: str) -> str | None:
    """Last fenced block whose info string (lowercased, trimmed) is python, py, python3 or empty."""
    blocks = [m.group(3) for m in _FENCE.finditer(answer) if m.group(2).strip().lower() in CODE_INFO_STRINGS]
    return blocks[-1] if blocks else None


def parse_verdict(output: str) -> str | None:
    words = output.split()
    if not words:
        return None
    w = words[0].strip(string.punctuation).upper()
    return w if w in ("CORRECT", "INCORRECT") else None


def leetcode_correct(truncated: bool, code: str | None, passed: bool | None) -> bool:
    return not truncated and code is not None and bool(passed)


def stackoverflow_correct(truncated: bool, verdict: str | None) -> bool:
    return not truncated and verdict == "CORRECT"


# ---------- verifier (app/agents/verifier_agent.py, unchanged) ----------

def run_verifier(query: str, answer: str, docs: Sequence[str]) -> dict:
    sys.dont_write_bytecode = True  # importing must not write .pyc files into app/ (tracked there)
    from app.agents.verifier_agent import VerifierAgent

    logging.getLogger("app.agents.verifier_agent").setLevel(logging.WARNING)
    agent = VerifierAgent()
    r = agent.verify(query=query, generated_answer=answer, retrieved_docs=[{"text": d} for d in docs])
    regen, reason = agent.suggest_regeneration(r)
    return {"is_hallucinating": bool(r["is_hallucinating"]), "suggest_regeneration": bool(regen),
            "regeneration_reason": reason, "confidence": r["confidence"], "total_claims": r["total_claims"],
            "unsupported_claims": len(r["unsupported_claims"]), "issues": r["issues"]}


def flag_rates(rows: Sequence[dict]) -> dict:
    """rows: {"correct": bool, "is_hallucinating": bool, "suggest_regeneration": bool}."""
    out = {}
    for name, keep in (("correct", True), ("incorrect", False)):
        sub = [r for r in rows if r["correct"] is keep]
        out[name] = {"n": len(sub), **{f: {"flagged": sum(r[f] for r in sub),
                                           "rate": (sum(r[f] for r in sub) / len(sub)) if sub else None}
                                       for f in ("is_hallucinating", "suggest_regeneration")}}
    return out


# ---------- statistics ----------

def condition_stats(correct: dict[str, Sequence[bool]], resamples: int = 10000, seed: int = 0) -> dict:
    """correct: condition -> per-query booleans aligned on the same query order (one domain)."""
    arr = {c: np.asarray(v, dtype=float) for c, v in correct.items()}
    n = len(next(iter(arr.values())))
    if any(len(v) != n for v in arr.values()):
        raise ValueError("conditions are not aligned")
    idx = bootstrap_indices(n, resamples, seed)
    return {"n": n,
            "accuracy": {c: {"correct": int(v.sum()), "accuracy": float(v.mean())} for c, v in arr.items()},
            "paired_differences": {f"{a}-{b}": paired_diff(arr[a], arr[b], idx)
                                   for a, b in (("B", "A"), ("C", "A"), ("C", "B"))},
            "bootstrap": {"resamples": resamples, "seed": seed, "interval": "95% percentile"}}


def nontruncated_differences(correct: dict[str, Sequence[bool]], truncated: dict[str, Sequence[bool]],
                             resamples: int = 10000, seed: int = 0) -> dict:
    """Exploratory (protocol addendum): each pairwise difference on the queries where neither answer was
    truncated. Each pair gets its own bootstrap index matrix (its n differs), drawn with the same seed."""
    out = {}
    for a, b in (("B", "A"), ("C", "A"), ("C", "B")):
        keep = ~(np.asarray(truncated[a], dtype=bool) | np.asarray(truncated[b], dtype=bool))
        n = int(keep.sum())
        x, y = np.asarray(correct[a], dtype=float)[keep], np.asarray(correct[b], dtype=float)[keep]
        out[f"{a}-{b}"] = {"n": n, **({"accuracy": {a: float(x.mean()), b: float(y.mean())},
                                       **paired_diff(x, y, bootstrap_indices(n, resamples, seed))} if n else {})}
    return out
