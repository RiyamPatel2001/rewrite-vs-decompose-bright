import ast
import json
import re

import pytest

from experiments.src.bright_data import load_config
from experiments.src.reformulation import (R4_TEMPLATE, config_hash, is_short, output_lines, parse, r4_needs_fallback,
                                           r4_parse, r4_prompt, read_rows, run_items, strip_marker)

CONFIG = "experiments/configs/reformulation.yaml"
APP_SOURCE = "app/featurization/feature_pipeline_bright.py"


# ---------- numbering rule (clarification 7) ----------

@pytest.mark.parametrize("line,expected", [
    ("1. binary search on answer", "binary search on answer"),
    ("2) two pointers", "two pointers"),
    ("3: sliding window", "sliding window"),
    ("10. union find", "union find"),
    ("  4.   heap", "heap"),
    ("- interval scheduling", "interval scheduling"),
    ("* greedy", "greedy"),
    ("• graph coloring", "graph coloring"),
    ("3.5 release notes for numpy", "3.5 release notes for numpy"),
    ("-1 index returned by find", "-1 index returned by find"),
    ("1.foo", "1.foo"),
    ("**1.** bold marker", "**1.** bold marker"),
    ("1. - nested", "- nested"),       # only one marker is removed
    ("Query 1: label", "Query 1: label"),
])
def test_strip_marker(line, expected):
    assert strip_marker(line).strip() == expected


def test_rule_matches_protocol_text():
    from experiments.src.reformulation import NUMBERING
    protocol = open("experiments/protocol.md", encoding="utf-8").read()
    assert NUMBERING.pattern in protocol


# ---------- parsing (clarifications 2, 3) ----------

def test_output_lines_drops_blank_and_marker_only_lines():
    assert output_lines("\n  \n1. a\n\n2.  \n- b  \n") == ["a", "b"]  # "2.  " is a marker followed by whitespace
    assert output_lines("1. \n") == []


def test_parse_single_joins_all_lines():
    assert parse("Graph search\n\nBFS shortest path\n", "single", "orig") == (["Graph search BFS shortest path"], False, 2)


def test_parse_multi_keeps_first_three():
    raw = "1. a b\n2. c d\n3. e f\n4. g h\n"
    assert parse(raw, "multi", "orig") == (["a b", "c d", "e f"], False, 4)


def test_parse_multi_with_one_or_two_lines():
    assert parse("only one query", "multi", "orig") == (["only one query"], False, 1)
    assert parse("1. x\n\n2. y", "multi", "orig") == (["x", "y"], False, 2)


def test_parse_empty_falls_back_to_step_input():
    for mode in ("single", "multi"):
        assert parse("  \n\n", mode, "step input") == (["step input"], True, 0)
    with pytest.raises(ValueError):
        parse("x", "other", "orig")


def test_short_is_fewer_than_five_words():
    assert is_short("a b c d", 5) and not is_short("a b c d e", 5)


# ---------- prompts are verbatim from the protocol ----------

def test_prompts_verbatim_in_protocol():
    cfg = load_config(CONFIG)
    protocol = open(cfg["protocol"], encoding="utf-8").read()
    methods = cfg["qwen"]["methods"]
    for name in ("r5", "r5b", "r6"):
        assert f'"{methods[name]["prompt"]}"' in protocol, name
    assert methods["r7"] == {"prompt_from": "r6", "parse": "multi", "input": "r5"}
    assert cfg["qwen"]["max_new_tokens"] == 200 and cfg["short_output_words"] == 5


def test_format_check_questions_are_not_bright_queries():
    import pyarrow.parquet as pq
    from huggingface_hub import try_to_load_from_cache

    data = load_config(load_config(CONFIG)["data_config"])
    texts = set()
    for domain in data["domains"]:
        path = try_to_load_from_cache(data["dataset"], f"examples/{domain}-00000-of-00001.parquet",
                                      revision=data["revision"], repo_type="dataset")
        if not isinstance(path, str):
            pytest.skip("BRIGHT not cached")
        texts |= set(pq.read_table(path, columns=["query"]).column("query").to_pylist())
    for q in load_config(CONFIG)["format_check_questions"]:
        assert not any(q[:60] in t for t in texts)


# ---------- R4 reproduces app/ ----------

def _app_prompt_fstring() -> ast.JoinedStr:
    tree = ast.parse(open(APP_SOURCE, encoding="utf-8").read())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "QueryReformulator")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "reformulate_query")
    return next(n.value for n in ast.walk(fn) if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", None) == "prompt")


def test_r4_template_matches_app_source():
    parts = []
    for v in _app_prompt_fstring().values:
        if isinstance(v, ast.Constant):
            parts.append(v.value)
        else:
            assert ast.unparse(v.value) == "query[:300]"
            parts.append("{q}")
    assert "".join(parts) == R4_TEMPLATE
    assert "statement, \nignoring" in R4_TEMPLATE  # trailing space before the newline is kept


def test_r4_generation_settings_match_app_source():
    src = open(APP_SOURCE, encoding="utf-8").read()
    f = load_config(CONFIG)["flan"]
    for snippet in ('model_name: str = "google/flan-t5-base"', f"max_length={f['input_max_length']}",
                    f"max_length={f['output_max_length']}", f"num_beams={f['num_beams']}",
                    "early_stopping=True", f"reformulated = query[:{f['fallback_chars']}]",
                    "torch_dtype=torch.float16"):
        assert snippet in src, snippet
    assert f["original_dtype"] == "float16" and f["dtype"] == "float32" and f["do_sample"] is False
    assert re.fullmatch(r"[0-9a-f]{40}", f["revision"])


def test_r4_prompt_truncates_query():
    p = r4_prompt("z" * 500)
    assert p.count("z") == 300 and p.endswith("\n\nMain question:")


def test_r4_fallback_same_as_original():
    assert r4_needs_fallback("short")                       # < 10 chars
    assert r4_needs_fallback("Merge two sorted lists")      # no keyword
    assert not r4_needs_fallback("How to merge two lists")
    assert not r4_needs_fallback("somewhat related text")   # substring match, as in the original
    q = "y" * 250
    assert r4_parse("Merge two sorted lists", q) == (["y" * 200], True, 1)
    assert r4_parse("Find the median", q) == (["Find the median"], False, 1)


# ---------- resumable saving ----------

class FakeGen:
    def __init__(self, fail_after=None):
        self.calls, self.fail_after = 0, fail_after

    def __call__(self, text):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise KeyboardInterrupt
        self.calls += 1
        return {"raw": "" if text == "empty" else f"1. q {text} one two three\n2. other", "finish_reason": "stop"}


ITEMS = [("0", "a", "original"), ("1", "empty", "original"), ("2", "c", "original")]
HEADER = {"config_hash": config_hash({"m": 1})}
PARSE = lambda raw, text: parse(raw, "multi", text)  # noqa: E731


def test_run_items_rows_and_flags(tmp_path):
    rows = run_items(tmp_path / "x.jsonl", HEADER, ITEMS, FakeGen(), PARSE, 5, log=lambda m: None)
    assert [r["id"] for r in rows] == ["0", "1", "2"]
    assert rows[0]["queries"] == ["q a one two three", "other"] and rows[0]["short"] == [False, True]
    assert rows[1]["fallback"] and rows[1]["queries"] == ["empty"]
    assert not rows[0]["hit_token_limit"] and not rows[0]["think_tag_seen"]
    assert json.loads((tmp_path / "x.config.json").read_text())["config_hash"] == HEADER["config_hash"]


def test_run_items_resumes(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        run_items(tmp_path / "x.jsonl", HEADER, ITEMS, FakeGen(fail_after=2), PARSE, 5, log=lambda m: None)
    assert set(read_rows(tmp_path / "x.jsonl")) == {"0", "1"}
    gen = FakeGen()
    rows = run_items(tmp_path / "x.jsonl", HEADER, ITEMS, gen, PARSE, 5, log=lambda m: None)
    assert gen.calls == 1 and len(rows) == 3


def test_run_items_refuses_config_or_input_change(tmp_path):
    run_items(tmp_path / "x.jsonl", HEADER, ITEMS, FakeGen(), PARSE, 5, log=lambda m: None)
    with pytest.raises(ValueError, match="config differs"):
        run_items(tmp_path / "x.jsonl", {"config_hash": "other"}, ITEMS, FakeGen(), PARSE, 5, log=lambda m: None)
    with pytest.raises(ValueError, match="different input"):
        run_items(tmp_path / "x.jsonl", HEADER, [("0", "changed", "original")], FakeGen(), PARSE, 5, log=lambda m: None)


def test_r7_items_chain_from_r5(tmp_path):
    from experiments.scripts.generate_queries import items_for
    from experiments.src.bright_data import Query

    qs = [Query("0", "orig zero", (), (), ""), Query("1", "orig one", (), (), "")]
    run_items(tmp_path / "r5" / "d.jsonl", HEADER, [("0", "orig zero", "original"), ("1", "empty", "original")],
              FakeGen(), lambda raw, text: parse(raw, "single", text), 5, log=lambda m: None)
    items, info = items_for("r7", {"input": "r5"}, qs, tmp_path, "d")
    assert items[0] == ("0", "q orig zero one two three other", "r5")
    assert items[1] == ("1", "orig one", "original (r5 empty)")  # empty R5 -> original query
    assert len(info["r5_file_sha256"]) == 64
    with pytest.raises(ValueError, match="incomplete"):
        items_for("r7", {"input": "r5"}, qs + [Query("2", "x", (), (), "")], tmp_path, "d")
