"""Match BRIGHT LeetCode queries to LeetCodeDataset problems by text (experiments/protocol.md, Generation study)."""
import difflib
import json
import re
from collections import defaultdict
from collections.abc import Sequence

from huggingface_hub import hf_hub_download


def normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower().replace("\\", "")).strip()


def statement(text: str) -> str:
    """Normalised text before the first "example 1" (all of it if absent)."""
    n = normalise(text)
    i = n.find("example 1")
    return (n[:i] if i >= 0 else n).strip()


def load_leetcodedataset(repo: str, revision: str, files: Sequence[str]) -> list[dict]:
    rows = []
    for f in files:
        path = hf_hub_download(repo, f, repo_type="dataset", revision=revision)
        with open(path, encoding="utf-8") as fh:
            rows += [json.loads(line) | {"source_file": f} for line in fh]
    return rows


def match(queries: dict[str, str], problems: list[dict], min_ratio: float) -> dict[str, dict]:
    """queries: id -> text. Returns id -> {"status": exact|fuzzy|unmatched, ...}; see the protocol for the rule."""
    by_statement = defaultdict(list)
    for i, p in enumerate(problems):
        by_statement[statement(p["problem_description"])].append(i)
    stmts = list(by_statement)
    out = {}
    for qid, text in queries.items():
        s = statement(text)
        exact = by_statement.get(s, [])
        if len(exact) == 1:
            out[qid] = {"status": "exact", "problem_index": exact[0], "ratio": 1.0}
            continue
        if len(exact) > 1:
            out[qid] = {"status": "unmatched", "reason": "several problems with an equal statement",
                        "candidates": [problems[i]["question_id"] for i in exact]}
            continue
        sm = difflib.SequenceMatcher(None, s)  # a = query statement, b = problem statement; default autojunk
        # real_quick_ratio and quick_ratio are upper bounds of ratio, so they only skip candidates below it.
        hits = []
        for t in stmts:
            sm.set_seq2(t)
            if sm.real_quick_ratio() >= min_ratio and sm.quick_ratio() >= min_ratio and (r := sm.ratio()) >= min_ratio:
                hits += [(r, i) for i in by_statement[t]]
        if len(hits) == 1:
            out[qid] = {"status": "fuzzy", "problem_index": hits[0][1], "ratio": hits[0][0]}
        else:
            out[qid] = {"status": "unmatched",
                        "reason": "no candidate" if not hits else "several candidates at or above the threshold",
                        "candidates": sorted((problems[i]["question_id"], r) for r, i in hits)}
    return out
