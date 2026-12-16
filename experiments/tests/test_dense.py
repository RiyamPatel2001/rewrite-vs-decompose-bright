import hashlib
import json

import numpy as np
import pytest

from experiments.src.dense import cosine_scores, encode_corpus_sharded, length_order

DIM = 4
META = {"model": "fake", "data_revision": "r1"}


def fake_vec(text: str) -> np.ndarray:
    v = np.frombuffer(hashlib.sha256(text.encode()).digest()[:DIM * 4], dtype=np.uint32).astype(np.float32) + 1
    return v / np.linalg.norm(v)


class FakeEncoder:
    def __init__(self, fail_after_calls: int | None = None):
        self.calls, self.texts, self.fail_after = 0, [], fail_after_calls

    def __call__(self, texts):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise KeyboardInterrupt("simulated interruption")
        self.calls += 1
        self.texts.extend(texts)
        return np.stack([fake_vec(t) for t in texts])


IDS = [f"d{i}" for i in range(10)]
TEXTS = ["x" * (i % 5 + 1) + str(i) for i in range(10)]


def run(enc, cache, **kw):
    args = dict(shard_size=4, batch_size=2, dim=DIM, meta=META, log=lambda m: None) | kw
    return encode_corpus_sharded(enc, IDS, TEXTS, cache, **args)


def test_output_is_in_corpus_order(tmp_path):
    emb, stats = run(FakeEncoder(), tmp_path)
    np.testing.assert_array_equal(emb, np.stack([fake_vec(t) for t in TEXTS]))
    assert stats["num_shards"] == 3


def test_shards_follow_length_order(tmp_path):
    enc = FakeEncoder()
    run(enc, tmp_path)
    assert enc.texts == [TEXTS[i] for i in length_order(TEXTS)]
    lens = [len(t) for t in enc.texts]
    assert lens == sorted(lens, reverse=True)


def test_resume_encodes_only_missing_shards(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        run(FakeEncoder(fail_after_calls=2), tmp_path)
    assert sorted(p.name for p in tmp_path.glob("shard_*.npy")) == ["shard_00000.npy", "shard_00001.npy"]
    assert not list(tmp_path.glob("*.tmp"))

    enc = FakeEncoder()
    emb, stats = run(enc, tmp_path)
    # one call re-encodes the spot-check sample of the 8 cached docs, one encodes the last (partial) shard
    assert enc.calls == 2 and stats["docs_encoded_this_session"] == 2
    assert stats["shards_reused"] == 2 and stats["cache_verification"]["sample_size"] == 8
    full, _ = run(FakeEncoder(), tmp_path / "fresh")
    np.testing.assert_array_equal(emb, full)


def test_corrupt_shard_is_reencoded(tmp_path):
    run(FakeEncoder(), tmp_path)
    np.save(tmp_path / "shard_00001.npy", np.zeros((3, DIM), dtype=np.float32))
    enc = FakeEncoder()
    emb, stats = run(enc, tmp_path)
    assert stats["docs_encoded_this_session"] == 4 and stats["shards_reused"] == 2
    np.testing.assert_array_equal(emb, np.stack([fake_vec(t) for t in TEXTS]))


def test_manifest_mismatch_raises(tmp_path):
    run(FakeEncoder(), tmp_path)
    with pytest.raises(ValueError, match="does not match"):
        run(FakeEncoder(), tmp_path, meta={"model": "other", "data_revision": "r1"})
    assert json.loads((tmp_path / "manifest.json").read_text())["model"] == "fake"


def test_changed_contents_with_same_ids_and_lengths_raise(tmp_path):
    run(FakeEncoder(), tmp_path)
    altered = [t[:-1] + ("#" if t[-1] != "#" else "@") for t in TEXTS]  # same ids, same lengths, new content
    with pytest.raises(ValueError, match="does not match"):
        encode_corpus_sharded(FakeEncoder(), IDS, altered, tmp_path, shard_size=4, batch_size=2, dim=DIM,
                              meta=META, log=lambda m: None)


def test_reuse_is_verified_and_logged(tmp_path):
    run(FakeEncoder(), tmp_path)
    enc = FakeEncoder()
    _, stats = run(enc, tmp_path, verify_sample=3)
    assert len(enc.texts) == 3  # only the spot-check sample was re-encoded
    v = stats["cache_verification"]
    assert v["passed"] and v["max_abs_diff"] == 0.0 and v["method"].startswith("manifest corpus_sha256")
    lines = (tmp_path / "verification.jsonl").read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["sample_size"] == 3


def _make_legacy(cache):
    m = json.loads((cache / "manifest.json").read_text())
    del m["corpus_sha256"]
    m["data_revision"] = "wrong-rev"
    (cache / "manifest.json").write_text(json.dumps(m))
    return m


def test_legacy_manifest_migrated_after_spot_check(tmp_path):
    run(FakeEncoder(), tmp_path)
    legacy = _make_legacy(tmp_path)
    emb, stats = run(FakeEncoder(), tmp_path)
    assert json.loads((tmp_path / "manifest.legacy.json").read_text()) == legacy
    new = json.loads((tmp_path / "manifest.json").read_text())
    assert new["data_revision"] == "r1" and "corpus_sha256" in new
    assert stats["cache_verification"]["method"].startswith("legacy manifest")
    np.testing.assert_array_equal(emb, np.stack([fake_vec(t) for t in TEXTS]))


def test_legacy_manifest_with_wrong_contents_fails(tmp_path):
    shuffled = TEXTS[1:] + TEXTS[:1]
    encode_corpus_sharded(FakeEncoder(), IDS, shuffled, tmp_path, shard_size=4, batch_size=2, dim=DIM,
                          meta=META, log=lambda m: None)
    _make_legacy(tmp_path)
    # Same lengths multiset is not enough: order hash differs -> rejected before any spot check.
    with pytest.raises(ValueError):
        run(FakeEncoder(), tmp_path)
    assert not (tmp_path / "manifest.legacy.json").exists()


def test_legacy_spot_check_catches_same_shape_different_text(tmp_path):
    run(FakeEncoder(), tmp_path)
    _make_legacy(tmp_path)
    for p in tmp_path.glob("shard_*.npy"):  # cached rows that don't belong to these texts
        np.save(p, np.roll(np.load(p), 1, axis=1))
    with pytest.raises(ValueError, match="do not match these document contents"):
        run(FakeEncoder(), tmp_path)
    assert not (tmp_path / "manifest.legacy.json").exists()


def test_require_cached(tmp_path):
    with pytest.raises(RuntimeError, match="require_cached"):
        run(FakeEncoder(), tmp_path, require_cached=True)


def test_shard_size_must_be_whole_batches(tmp_path):
    with pytest.raises(ValueError, match="multiple"):
        run(FakeEncoder(), tmp_path, shard_size=3)


def test_cosine_scores_hand_computed():
    q = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
    d = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8], [3.0, 4.0]], dtype=np.float32)
    np.testing.assert_allclose(cosine_scores(q, d), [[1.0, 0.0, 0.6, 0.6], [0.0, 1.0, 0.8, 0.8]], atol=1e-6)


# ---------- real model (skipped unless cached and mps available) ----------

def _model_ready() -> bool:
    import torch
    from huggingface_hub import try_to_load_from_cache

    from experiments.src.bright_data import load_config
    cfg = load_config("experiments/configs/sbert.yaml")
    path = try_to_load_from_cache(cfg["model"]["id"], "model.safetensors", revision=cfg["model"]["revision"])
    return isinstance(path, str) and torch.backends.mps.is_available()


@pytest.mark.skipif(not _model_ready(), reason="SBERT model not cached or mps unavailable")
def test_real_model_dims_norm_and_padding_invariance():
    from experiments.src.bright_data import load_config
    from experiments.src.dense import load_model, make_encode_fn

    cfg = load_config("experiments/configs/sbert.yaml")
    encode = make_encode_fn(load_model(cfg), cfg)
    short, long = "two sum with a hash map", "dynamic programming " * 150
    alone = encode([short])
    with_long = encode([short, long])  # same text, padded to a much longer batch
    assert alone.shape == (1, 768)
    np.testing.assert_allclose(np.linalg.norm(with_long, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(alone[0], with_long[0], atol=1e-4)
    np.testing.assert_array_equal(encode([short]), alone)  # deterministic
