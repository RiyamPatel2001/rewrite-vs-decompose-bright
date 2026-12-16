"""Sampling and rendering for manual failure labelling (experiments/protocol.md, "Failure labelling")."""
import csv
import io
import re
from collections.abc import Sequence

import numpy as np

from experiments.src.bright_data import Query, has_gold_answer
from experiments.src.evaluation import Ranking

SHEET_COLUMNS = ["order", "domain", "query_id", "file", "primary_category", "secondary_category", "note"]


def qid_key(qid: str) -> int:
    return int(qid)


def failure_population(run: dict[str, Ranking], queries: Sequence[Query], top_n: int = 10) -> list[str]:
    """Query ids whose top_n contains no gold document, ordered by integer id."""
    gold = {q.id: set(q.gold_ids) for q in queries}
    return sorted((qid for qid, r in run.items() if not gold[qid] & {d for d, _ in r[:top_n]}), key=qid_key)


def draw_sample(population: list[str], size: int, seed: int) -> list[str]:
    """numpy.random.default_rng(seed).choice(n, size=min(size, n), replace=False), in draw order."""
    picks = np.random.default_rng(seed).choice(len(population), size=min(size, len(population)), replace=False)
    return [population[i] for i in picks]


def draw_round2(samples: dict[str, list[str]], per_domain: int, seed: int,
                domain_order: Sequence[str]) -> list[tuple[str, str]]:
    """One generator: choice per domain (in domain_order, over that domain's sample in draw order),
    then a permutation of the combined list."""
    rng = np.random.default_rng(seed)
    chosen = []
    for d in domain_order:
        picks = rng.choice(len(samples[d]), size=min(per_domain, len(samples[d])), replace=False)
        chosen += [(d, samples[d][i]) for i in picks]
    return [chosen[i] for i in rng.permutation(len(chosen))]


def truncate(text: str, limit: int) -> tuple[str, str]:
    """(shown text, note saying how much is shown)."""
    if len(text) <= limit:
        return text, f"[full text: {len(text):,} characters]"
    return text[:limit], f"[truncated: showing first {limit:,} of {len(text):,} characters]"


def fenced(text: str) -> str:
    """Code fence longer than any backtick run in the text, so the document cannot break the markdown."""
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}text\n{text}\n{fence}"


def render_query(domain: str, number: int, q: Query, docs: dict[str, str], top: Ranking,
                 limits: dict[str, int]) -> str:
    parts = [f"# {domain} — item {number:02d} — query id {q.id}", "",
             "## Question", "", fenced(q.query), ""]
    if has_gold_answer(q.gold_answer):
        shown, note = truncate(q.gold_answer, limits["gold"])
        parts += ["## Reference answer (BRIGHT gold_answer)", "", note, "", fenced(shown), ""]
    parts += [f"## Gold documents ({len(q.gold_ids)})", ""]
    for i, g in enumerate(q.gold_ids, 1):
        shown, note = truncate(docs[g], limits["gold"])
        parts += [f"### Gold {i}: `{g}`", "", note, "", fenced(shown), ""]
    parts += [f"## Retrieved top {len(top)} (original query, fused BM25+SBERT, rank order)", "",
              f"{len(q.excluded_ids)} excluded document(s) were removed before ranking and are not shown.", ""]
    for rank, (d, _) in enumerate(top, 1):
        shown, note = truncate(docs[d], limits["retrieved"])
        parts += [f"### Rank {rank}: `{d}`", "", note, "", fenced(shown), ""]
    return "\n".join(parts)


def label_sheet(rows: Sequence[tuple[str, str, str]]) -> str:
    """Blank sheet; rows are (domain, query_id, file) in labelling order."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(SHEET_COLUMNS)
    for i, (d, qid, f) in enumerate(rows, 1):
        w.writerow([i, d, qid, f, "", "", ""])
    return buf.getvalue()


def first_gold_rank(ranking: Ranking, gold: set[str]) -> int | None:
    return next((i for i, (d, _) in enumerate(ranking, 1) if d in gold), None)
