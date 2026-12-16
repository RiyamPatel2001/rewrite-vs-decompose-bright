import csv
import io

import numpy as np
import pytest

from experiments.src.bright_data import Query, load_config
from experiments.src.failure_labelling import (SHEET_COLUMNS, draw_round2, draw_sample, failure_population, fenced,
                                               first_gold_rank, label_sheet, render_query, truncate)

CFG = load_config("experiments/configs/failure_labelling.yaml")


def _r(*ids):
    return [(d, float(len(ids) - i)) for i, d in enumerate(ids)]


def test_population_is_no_gold_in_top_n_ordered_by_int_id():
    qs = [Query("10", "q", ("g",), (), ""), Query("2", "q", ("g",), (), ""), Query("3", "q", ("g",), (), "")]
    run = {"10": _r("x", "y"), "2": _r("a", "g"), "3": _r(*[f"n{i}" for i in range(10)], "g")}  # "3": gold at rank 11
    assert failure_population(run, qs, top_n=10) == ["3", "10"]


def test_sample_rule_and_size():
    pop = [str(i) for i in range(74)]
    s = draw_sample(pop, 30, 0)
    assert len(s) == len(set(s)) == 30
    assert s == [pop[i] for i in np.random.default_rng(0).choice(74, size=30, replace=False)]
    assert draw_sample(pop, 30, 0) == s
    assert sorted(draw_sample(pop[:12], 30, 0)) == sorted(pop[:12])  # all of them if fewer


def test_round2_rule():
    samples = {"leetcode": [f"l{i}" for i in range(30)], "stackoverflow": [f"s{i}" for i in range(30)]}
    r2 = draw_round2(samples, 10, 1, ["leetcode", "stackoverflow"])
    rng = np.random.default_rng(1)
    a = [("leetcode", f"l{i}") for i in rng.choice(30, size=10, replace=False)]
    b = [("stackoverflow", f"s{i}") for i in rng.choice(30, size=10, replace=False)]
    assert r2 == [(a + b)[i] for i in rng.permutation(20)]
    assert sum(d == "leetcode" for d, _ in r2) == 10 and len(set(r2)) == 20


def test_truncate_notes():
    assert truncate("abc", 5) == ("abc", "[full text: 3 characters]")
    shown, note = truncate("x" * 7345, 1500)
    assert len(shown) == 1500 and note == "[truncated: showing first 1,500 of 7,345 characters]"


def test_fence_survives_backticks_in_documents():
    text = "code ````` inside"
    out = fenced(text)
    assert out.startswith("``````text\n") and out.endswith("\n``````")


def test_render_shows_only_allowed_content():
    q = Query("7", "How do I X?", ("g1",), ("ex",), "Use Y.")
    docs = {"g1": "gold text " * 1000, "d1": "doc one", "d2": "doc two " * 400}
    md = render_query("stackoverflow", 3, q, docs, _r("d1", "d2"), {"retrieved": 1500, "gold": 6000})
    assert "How do I X?" in md and "Use Y." in md
    assert "### Rank 1: `d1`" in md and md.index("Rank 1") < md.index("Rank 2")
    assert "[truncated: showing first 6,000 of 10,000 characters]" in md
    assert "[truncated: showing first 1,500 of 3,200 characters]" in md
    assert "1 excluded document(s)" in md and "`ex`" not in md
    for word in ("r5", "r6", "qwen", "flan", "method", "reasoning"):
        assert word not in md.lower()


def test_no_reference_answer_section_for_na():
    q = Query("1", "q", ("g",), (), "N/A")
    md = render_query("leetcode", 1, q, {"g": "t", "d": "u"}, _r("d"), {"retrieved": 10, "gold": 10})
    assert "Reference answer" not in md


def test_label_sheets_blank_and_ordered():
    sheet = label_sheet([("leetcode", "5", "leetcode/01_q5.md"), ("stackoverflow", "9", "stackoverflow/01_q9.md")])
    rows = list(csv.reader(io.StringIO(sheet)))
    assert rows[0] == SHEET_COLUMNS
    assert rows[1] == ["1", "leetcode", "5", "leetcode/01_q5.md", "", "", ""]
    assert all(r[4:] == ["", "", ""] for r in rows[1:])


def test_first_gold_rank():
    assert first_gold_rank(_r("a", "b", "g"), {"g"}) == 3
    assert first_gold_rank(_r("a"), {"g"}) is None


def test_config_matches_protocol():
    protocol = open("experiments/protocol.md", encoding="utf-8").read()
    assert CFG["truncate_chars"] == {"retrieved": 1500, "gold": 6000}
    assert CFG["sample"] == {"size": 30, "seed": 0} and CFG["round2"]["seed"] == 1 and CFG["round2"]["per_domain"] == 10
    for c in CFG["categories"]:
        assert c in protocol
    assert "default_rng(0).choice(n, size=min(30, n), replace=False)" in protocol


def test_key_is_committed_after_both_labelling_passes():
    import subprocess

    # The key was git-ignored until both labelling passes were done (protocol); it is committed since 6621d42.
    res = subprocess.run(["git", "ls-files", "--error-unmatch", f"{CFG['key_dir']}/method_hits.json"],
                         capture_output=True)
    assert res.returncode == 0
    res = subprocess.run(["git", "check-ignore", "-q", f"{CFG['export_dir']}/labels_round1.csv"])
    assert res.returncode == 1  # the export is committed
