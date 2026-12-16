import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from experiments.src import generation as G
from experiments.src import sandbox
from experiments.src.bright_data import load_config

PROTOCOL = Path("experiments/protocol.md").read_text(encoding="utf-8")
CFG = load_config("experiments/configs/generation.yaml")


def _protocol_literal(s: str) -> str:
    """How the protocol writes a string: inside double quotes with newlines as \\n."""
    return s.replace("\n", "\\n")


@pytest.mark.parametrize("text", [G.SYSTEM, G.LEETCODE_SUFFIX.replace("{starter_code}", "{starter_code}"),
                                  G.JUDGE_SYSTEM, G.JUDGE_USER.replace("{question}", "{BRIGHT query}")])
def test_prompts_are_verbatim_in_protocol(text):
    assert f'"{_protocol_literal(text)}"' in PROTOCOL


def test_user_message_layout_per_condition():
    assert G.user_message("Q?", []) == "Question:\nQ?"
    assert G.user_message("Q?", ["d1", "d2"]) == "Documents:\n\n[1]\nd1\n\n[2]\nd2\n\nQuestion:\nQ?"
    lc = G.user_message("Q?", [], "class Solution:\n    def f(self): ")
    assert lc == ("Question:\nQ?\n\nWrite a Python 3 solution using this starter code:\n```python\n"
                  "class Solution:\n    def f(self): \n```\nGive the complete solution in one ```python code block.")
    msgs = G.answer_messages("Q?", ["d"], None)
    assert msgs[0] == {"role": "system", "content": G.SYSTEM} and msgs[1]["role"] == "user"


def test_protocol_user_templates_match_code():
    assert '"Documents:\\n\\n[1]\\n{document 1}\\n\\n[2]\\n{document 2}\\n\\n...\\n\\nQuestion:\\n{BRIGHT query}"' in PROTOCOL
    assert 'condition A: "Question:\\n{BRIGHT query}"' in PROTOCOL


def test_truncate_doc_with_toy_tokenizer():
    enc = lambda t: t.split()  # noqa: E731  one token per word
    dec = lambda ids: " ".join(ids)  # noqa: E731
    assert G.truncate_doc("a b c", enc, dec, 3) == ("a b c", False, 3)
    assert G.truncate_doc("a b c d", enc, dec, 3) == ("a b c\n[document truncated]", True, 4)
    assert "[document truncated]" in PROTOCOL


def test_condition_doc_ids_caps_and_drops():
    r3 = [f"r{i}" for i in range(100)]
    gold = [f"g{i}" for i in range(7)]
    assert G.condition_doc_ids("A", r3, gold) == ([], 0)
    assert G.condition_doc_ids("B", r3, gold) == (["r0", "r1", "r2", "r3", "r4"], 0)
    assert G.condition_doc_ids("C", r3, gold) == (["g0", "g1", "g2", "g3", "g4"], 2)
    assert G.condition_doc_ids("C", r3, gold[:2]) == (["g0", "g1"], 0)
    with pytest.raises(ValueError):
        G.condition_doc_ids("D", r3, gold)


@pytest.mark.parametrize("answer, expected", [
    ("text\n```python\na = 1\n```\nmore\n```py\nb = 2\n```\n", "b = 2\n"),       # last eligible block
    ("```python\na = 1\n```\n```text\nnot code\n```\n", "a = 1\n"),             # skips other info strings
    ("```\nplain = 1\n```", "plain = 1\n"),                                     # empty info string
    ("```Python3 \nx = 1\n```", "x = 1\n"),                                     # case and spaces
    ("````python\ns = '```'\n````", "s = '```'\n"),                              # longer fence
    ("no code here", None),
    ("```python\nunterminated = 1\n", None),
    ("```java\nint x;\n```", None),
])
def test_extract_code(answer, expected):
    assert G.extract_code(answer) == expected


@pytest.mark.parametrize("out, verdict", [
    ("CORRECT", "CORRECT"), ("correct.", "CORRECT"), ("INCORRECT\nbecause", "INCORRECT"),
    ("**Incorrect**", "INCORRECT"), ("  Correct, the", "CORRECT"), ("", None), ("Yes", None),
    ("The answer is CORRECT", None),
])
def test_parse_verdict(out, verdict):
    assert G.parse_verdict(out) == verdict


def test_correctness_rules():
    assert G.leetcode_correct(False, "code", True)
    assert not G.leetcode_correct(True, "code", True)       # truncated counts as incorrect
    assert not G.leetcode_correct(False, None, None)
    assert not G.leetcode_correct(False, "code", False)
    assert G.stackoverflow_correct(False, "CORRECT")
    assert not G.stackoverflow_correct(True, "CORRECT")
    assert not G.stackoverflow_correct(False, None)


def test_sample_rules():
    pops = {"leetcode": [str(i) for i in (5, 1, 30, 2)] + [str(i) for i in range(100, 160)],
            "stackoverflow": [str(i) for i in range(117)]}
    s = G.draw_samples(pops, 50, 0)
    lc = sorted(pops["leetcode"], key=int)
    assert s["leetcode"] == [lc[i] for i in np.random.default_rng(0).choice(64, size=50, replace=False)]
    assert s["stackoverflow"] == [str(i) for i in np.random.default_rng(0).choice(117, size=50, replace=False)]
    assert G.draw_samples({"x": ["1", "2"]}, 50, 0)["x"] in (["1", "2"], ["2", "1"])

    so = [f"s{i}" for i in range(50)]
    items = G.hand_check_items(so, 10, 1)
    rng = np.random.default_rng(1)
    chosen = [(c, so[i]) for c in "ABC" for i in rng.choice(50, size=10, replace=False)]
    assert items == [chosen[i] for i in rng.permutation(30)]
    assert sorted(c for c, _ in items) == ["A"] * 10 + ["B"] * 10 + ["C"] * 10

    assert G.judge_order(150) == list(np.random.default_rng(0).permutation(150))


def test_verifier_wrapper_runs_app_agent():
    docs = ["Use two pointers starting from both ends of the array.",
            "Track maximum height and calculate water at each position."]
    v = G.run_verifier("q", "Use two pointers from both ends of the array and track the maximum height.", docs)
    assert set(v) >= {"is_hallucinating", "suggest_regeneration", "confidence", "total_claims", "issues"}
    assert v["is_hallucinating"] is False
    v2 = G.run_verifier("q", "Quantum entanglement teleports photons across distant galaxies instantly.", docs)
    assert v2["is_hallucinating"] is True and v2["suggest_regeneration"] is True
    assert G.run_verifier("q", "anything at all here goes beyond the docs", [])["is_hallucinating"] is True


def test_flag_rates():
    rows = [{"correct": True, "is_hallucinating": True, "suggest_regeneration": True},
            {"correct": True, "is_hallucinating": False, "suggest_regeneration": False},
            {"correct": False, "is_hallucinating": True, "suggest_regeneration": False}]
    r = G.flag_rates(rows)
    assert r["correct"]["n"] == 2 and r["correct"]["is_hallucinating"] == {"flagged": 1, "rate": 0.5}
    assert r["incorrect"]["suggest_regeneration"] == {"flagged": 0, "rate": 0.0}
    assert G.flag_rates([])["correct"]["is_hallucinating"]["rate"] is None


def test_condition_stats():
    a = [False, False, True, False]
    b = [True, False, True, True]
    c = [True, True, True, True]
    s = G.condition_stats({"A": a, "B": b, "C": c}, resamples=2000, seed=0)
    assert s["accuracy"]["B"] == {"correct": 3, "accuracy": 0.75}
    assert s["paired_differences"]["B-A"]["estimate"] == pytest.approx(0.5)
    assert s["paired_differences"]["C-B"]["estimate"] == pytest.approx(0.25)
    d = s["paired_differences"]["C-A"]
    assert d["ci_low"] <= d["estimate"] <= d["ci_high"]
    with pytest.raises(ValueError):
        G.condition_stats({"A": a, "B": b[:3], "C": c})


def test_check_image_refuses_mismatch(monkeypatch):
    monkeypatch.setattr(sandbox, "image_id", lambda tag: "sha256:other")
    with pytest.raises(RuntimeError, match="expected sha256:want"):
        sandbox.check_image("t", "sha256:want")
    monkeypatch.setattr(sandbox, "image_id", lambda tag: None)
    with pytest.raises(RuntimeError):
        sandbox.check_image("t", "sha256:want")
    monkeypatch.setattr(sandbox, "image_id", lambda tag: "sha256:want")
    sandbox.check_image("t", "sha256:want")


@pytest.mark.skipif(not shutil.which("docker"), reason="Docker not available")
def test_current_sandbox_image_is_the_reference_check_image():
    ref = json.loads((Path(CFG["output_dir"]) / "reference_check.json").read_text())
    if sandbox.image_id(CFG["sandbox"]["image_tag"]) is None:
        pytest.skip("sandbox image not built")
    sandbox.check_image(CFG["sandbox"]["image_tag"], ref["image"]["image_id"])


def test_smoke_queries_must_be_outside_sample(tmp_path):
    ref = json.loads((Path(CFG["output_dir"]) / "reference_check.json").read_text())
    drawn = G.draw_samples({"leetcode": ref["population_for_sampling"]}, 50, 0)["leetcode"]
    r = subprocess.run(["python", "-m", "experiments.scripts.generation_study", "sample", "--out-dir", str(tmp_path),
                        "--queries", f"leetcode={drawn[0]}"], capture_output=True, text=True)
    assert r.returncode != 0 and "in the drawn sample" in r.stderr


def test_answer_token_limit_follows_protocol_amendment():
    assert CFG["study"]["answer_max_new_tokens"] == 2048
    assert ("Amendment before any sampled query was run: max new tokens raised from 1,024 to 2,048 for all "
            "conditions and both domains") in PROTOCOL
    assert CFG["study"]["judge_max_new_tokens"] == 8  # the judge limit is unchanged


def test_verifier_import_writes_no_bytecode_into_app():
    import sys

    before = {p: p.stat().st_mtime for p in Path("app/agents/__pycache__").glob("verifier_agent*.pyc")}
    sys.modules.pop("app.agents.verifier_agent", None)
    G.run_verifier("q", "some answer text that is long enough", ["doc"])
    after = {p: p.stat().st_mtime for p in Path("app/agents/__pycache__").glob("verifier_agent*.pyc")}
    assert after == before


def test_nontruncated_differences_drop_pairs_with_any_truncation():
    correct = {"A": [True, False, False, True], "B": [True, True, False, False], "C": [False, True, True, True]}
    trunc = {"A": [False, False, True, False], "B": [False, False, False, True], "C": [True, False, False, False]}
    r = G.nontruncated_differences(correct, trunc, resamples=2000, seed=0)
    # B-A keeps queries 0,1 (2 has A truncated, 3 has B truncated): B=[1,1], A=[1,0] -> 0.5
    assert r["B-A"]["n"] == 2 and r["B-A"]["estimate"] == pytest.approx(0.5)
    # C-A keeps 1,3: C=[1,1], A=[0,1] -> 0.5 ; C-B keeps 1,2: C=[1,1], B=[1,0] -> 0.5
    assert r["C-A"]["n"] == 2 and r["C-A"]["estimate"] == pytest.approx(0.5)
    assert r["C-B"]["n"] == 2 and r["C-B"]["accuracy"] == {"C": 1.0, "B": 0.5}
    none = G.nontruncated_differences({"A": [True], "B": [True], "C": [True]},
                                      {"A": [True], "B": [False], "C": [False]})
    assert none["B-A"] == {"n": 0} and none["C-B"]["n"] == 1
