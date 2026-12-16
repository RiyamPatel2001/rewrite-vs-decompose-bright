import shutil
import subprocess

import pytest

from experiments.src.bright_data import load_config
from experiments.src.leetcode_match import match, normalise, statement
from experiments.src.sandbox import program, run

CFG = load_config("experiments/configs/generation.yaml")


def test_normalise_bright_markdown_equals_dataset_plain_text():
    bright = "Given `n` integers, **Input:** height = \\[0,1\\]\n*   `1 <= n <= 2 * 104`"
    plain = "Given n integers, Input: height = [0,1]\n1 <= n <= 2 * 104"
    assert normalise(bright) == normalise(plain) == "given n integers input height 0 1 1 n 2 104"


def test_statement_stops_at_example_1_and_falls_back_to_all():
    assert statement("Do X.\n\n**Example 1:**\nInput: 1") == "do x"
    assert statement("Do X. No examples.") == "do x no examples"
    assert statement("Example 10 first. Example 1: here") == ""  # literal rule: 'example 10' contains 'example 1'


def _p(qid, text):
    return {"question_id": qid, "problem_description": text}


def test_match_exact_fuzzy_and_unmatched():
    base = "given an array of integers return the indices of the two numbers that add up to a target value " * 3
    problems = [_p(1, base + "Example 1: x"), _p(2, "completely different problem about trees Example 1:"),
                _p(3, "dup statement Example 1: a"), _p(4, "dup statement Example 1: b")]
    out = match({"q_exact": base, "q_fuzzy": base.replace("target value", "target sum"),
                 "q_none": "nothing alike at all", "q_dup": "Dup statement"}, problems, 0.90)
    assert out["q_exact"] == {"status": "exact", "problem_index": 0, "ratio": 1.0}
    assert out["q_fuzzy"]["status"] == "fuzzy" and out["q_fuzzy"]["problem_index"] == 0
    assert 0.90 <= out["q_fuzzy"]["ratio"] < 1
    assert out["q_none"]["status"] == "unmatched" and out["q_none"]["reason"] == "no candidate"
    assert out["q_dup"]["status"] == "unmatched" and out["q_dup"]["candidates"] == [3, 4]


def test_match_several_fuzzy_candidates_is_unmatched():
    a = "find the longest substring without repeating characters in the string s " * 2
    problems = [_p(1, a + " variant one"), _p(2, a + " variant two")]
    out = match({"q": a}, problems, 0.90)
    assert out["q"]["status"] == "unmatched" and [c[0] for c in out["q"]["candidates"]] == [1, 2]


def test_program_layout():
    p = {"prompt": "HDR", "test": "def check(c):\n    assert c(1) == 2", "entry_point": "Solution().f"}
    assert program(p, "CODE") == "HDR\nCODE\ndef check(c):\n    assert c(1) == 2\ncheck(Solution().f)\n"


# ---- sandbox (needs Docker and the built image) ----

def _docker_ready():
    if not shutil.which("docker"):
        return False
    r = subprocess.run(["docker", "image", "inspect", CFG["sandbox"]["image_tag"]], capture_output=True)
    return r.returncode == 0


docker = pytest.mark.skipif(not _docker_ready(), reason="Docker or sandbox image not available")
SB = CFG["sandbox"] | {"timeout_s": 5}


@docker
def test_sandbox_pass_fail_and_timeout():
    assert run(SB, "assert 1 + 1 == 2\n")["status"] == "pass"
    assert run(SB, "assert 1 + 1 == 3\n")["status"] == "fail"
    assert run(SB, "while True: pass\n")["status"] == "timeout"


@docker
def test_sandbox_has_no_network_readonly_fs_nonroot_and_sortedcontainers():
    net = "import socket\ntry:\n    socket.create_connection(('1.1.1.1', 53), timeout=2)\nexcept OSError:\n    raise SystemExit(0)\nraise SystemExit(1)\n"
    assert run(SB, net)["status"] == "pass"
    assert run(SB, "open('/etc/x', 'w')\n")["status"] == "fail"
    assert run(SB, "open('/tmp/x', 'w').write('ok')\n")["status"] == "pass"
    assert run(SB, "import os\nassert os.getuid() == 65534\n")["status"] == "pass"
    assert run(SB, "from sortedcontainers import SortedList\nassert list(SortedList([3, 1])) == [1, 3]\n")["passed"]


@docker
def test_sandbox_raises_when_docker_cannot_start():
    with pytest.raises(RuntimeError):
        run(SB | {"image_tag": "codeqa-sandbox:does-not-exist"}, "pass\n")
