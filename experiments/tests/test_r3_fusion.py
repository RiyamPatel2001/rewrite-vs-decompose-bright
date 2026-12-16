import hashlib
import json

import pytest

from experiments.scripts.run_r3_fusion import fuse_runs, verified_path
from experiments.src.bright_data import load_config


def _r(*ids):
    return [(d, float(len(ids) - i)) for i, d in enumerate(ids)]


def test_fuse_runs_hand_computed_equal_weight():
    r3 = {"q": _r("a", "b", "c")}
    m = {"q": _r("c", "d")}
    # c: 1/63 + 1/61; a: 1/61; b and d: 1/62 each, tie -> d first (doc_id desc)
    fused = fuse_runs(r3, m, k=60, top_k=100)["q"]
    assert [d for d, _ in fused] == ["c", "a", "d", "b"]
    assert fused == fuse_runs(m, r3, k=60, top_k=100)["q"]  # equal weight: input order does not matter


def test_fuse_runs_requires_same_queries():
    with pytest.raises(ValueError):
        fuse_runs({"q1": _r("a")}, {"q2": _r("a")}, 60, 100)


def test_verified_path_checks_manifest(tmp_path):
    p = tmp_path / "run.json"
    p.write_text("{}")
    good = {"files": [{"path": str(p), "sha256": hashlib.sha256(b"{}").hexdigest()}]}
    assert verified_path(p, good) == hashlib.sha256(b"{}").hexdigest()
    with pytest.raises(ValueError, match="differs"):
        verified_path(p, {"files": [{"path": str(p), "sha256": "0" * 64}]})
    with pytest.raises(ValueError, match="not in the manifest"):
        verified_path(p, {"files": []})


def test_config_matches_protocol():
    cfg = load_config("experiments/configs/r3_fusion.yaml")
    assert cfg["methods"] == ["r5", "r5b", "r6", "r7"] and cfg["models"] == ["qwen3.5-4b", "qwen3.5-9b"]
    assert cfg["rrf_k"] == 60 and cfg["bootstrap"] == load_config("experiments/configs/llm_retrieval.yaml")["analysis"]["bootstrap"]
    assert "fuse the saved fused R3 top-100 with the saved fused method top-100" in open("experiments/protocol.md").read()
