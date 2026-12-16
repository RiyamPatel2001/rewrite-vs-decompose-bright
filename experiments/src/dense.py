"""Dense retrieval as in BRIGHT's retrieval_sbert_bge (model_id="sbert"), with resumable shards.

BRIGHT encodes the whole corpus in one model.encode call, which sorts texts by
-len(text) and batches them in that order. We apply the same sort to the whole
corpus and cut it into shards of whole batches, so each shard's batches are the
ones a single call would form (up to the order of equal-length texts, which only
changes masked padding). Shards are written atomically and reused on resume.
"""
import hashlib
import json
import os
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

EncodeFn = Callable[[list[str]], np.ndarray]


def load_model(cfg: dict):
    import torch
    from sentence_transformers import SentenceTransformer

    if cfg["encode"]["device"] == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("mps requested but not available; refusing to fall back to CPU")
    torch.manual_seed(cfg["encode"]["seed"])
    model = SentenceTransformer(cfg["model"]["id"], revision=cfg["model"]["revision"], device=cfg["encode"]["device"])
    if model.max_seq_length != cfg["model"]["max_seq_length"]:
        raise ValueError(f"max_seq_length is {model.max_seq_length}, config says {cfg['model']['max_seq_length']}")
    if model._can_flatten_inputs():
        raise RuntimeError("encode would interleave lengths; shard ordering no longer matches one encode call")
    return model


def make_encode_fn(model, cfg: dict) -> EncodeFn:
    def encode(texts: list[str]) -> np.ndarray:
        return model.encode(texts, batch_size=cfg["encode"]["batch_size"], show_progress_bar=False,
                            normalize_embeddings=cfg["encode"]["normalize_embeddings"], convert_to_numpy=True)
    return encode


def length_order(texts: Sequence[str]) -> np.ndarray:
    return np.argsort([-len(t) for t in texts])  # the same call sentence-transformers makes in encode


def _sha256(items: Sequence[str]) -> str:
    h = hashlib.sha256()
    for x in items:
        h.update(x.encode("utf-8") + b"\0")
    return h.hexdigest()


def _valid_shard(arr: np.ndarray, rows: int, dim: int) -> bool:
    return (arr.shape == (rows, dim) and arr.dtype == np.float32 and bool(np.isfinite(arr).all())
            and bool(np.allclose(np.linalg.norm(arr, axis=1), 1.0, atol=1e-3)))


LEGACY_FIELDS = {"data_revision", "corpus_sha256"}  # absent or wrong in caches written before content hashing


def _spot_check(encode: EncodeFn, texts: Sequence[str], cached: dict[int, np.ndarray], order: np.ndarray,
                shard_size: int, sample_size: int, seed: int) -> dict:
    """Re-encode a fixed-seed sample of cached documents and compare with the cached rows."""
    positions = np.concatenate([np.arange(s * shard_size, s * shard_size + len(a)) for s, a in sorted(cached.items())])
    pick = np.sort(np.random.default_rng(seed).choice(positions, size=min(sample_size, len(positions)), replace=False))
    stored = np.stack([cached[p // shard_size][p % shard_size] for p in pick])
    fresh = np.asarray(encode([texts[order[p]] for p in pick]), dtype=np.float32)
    return {"sample_size": int(len(pick)), "seed": seed,
            "max_abs_diff": float(np.abs(fresh - stored).max()),
            "min_cosine": float((fresh * stored).sum(axis=1).min())}


def encode_corpus_sharded(encode: EncodeFn, ids: Sequence[str], texts: Sequence[str], cache_dir: str | Path,
                          shard_size: int, batch_size: int, dim: int, meta: dict,
                          log: Callable[[str], None] = print,
                          after_shard: Callable[[], None] | None = None,
                          verify_sample: int = 512, verify_seed: int = 0, verify_max_abs_diff: float = 1e-3,
                          require_cached: bool = False) -> tuple[np.ndarray, dict]:
    """Embeddings in corpus order, shape (len(texts), dim). Returns (embeddings, stats).

    Reusing cached shards requires the manifest's content hash (ids + texts) to match
    the texts given here, and a re-encoded fixed-seed sample to match the cached rows.
    A legacy manifest without a content hash is accepted only if everything else
    matches and the sample check passes; it is then kept as manifest.legacy.json and
    replaced by a manifest for the verified texts. Each check is appended to
    verification.jsonl.
    """
    from experiments.src.bright_data import corpus_sha256

    if shard_size % batch_size:
        raise ValueError("shard_size must be a multiple of batch_size")
    if "data_revision" not in meta:
        raise ValueError("meta must record data_revision")
    n = len(texts)
    order = length_order(texts)
    num_shards = (n + shard_size - 1) // shard_size
    manifest = {**meta, "num_docs": n, "dim": dim, "shard_size": shard_size, "batch_size": batch_size,
                "num_shards": num_shards, "ids_sha256": _sha256(ids),
                "order_sha256": hashlib.sha256(order.astype(np.int64).tobytes()).hexdigest(),
                "corpus_sha256": corpus_sha256(list(ids), list(texts))}

    cache = Path(cache_dir).expanduser()
    cache.mkdir(parents=True, exist_ok=True)
    mpath = cache / "manifest.json"
    legacy = False
    if mpath.exists():
        old = json.loads(mpath.read_text())
        if old != manifest:
            drop = lambda m: {k: v for k, v in m.items() if k not in LEGACY_FIELDS}
            if "corpus_sha256" in old or drop(old) != drop(manifest):
                raise ValueError(f"{mpath} does not match this corpus/config; use a new cache dir or delete it")
            legacy = True
    else:
        mpath.write_text(json.dumps(manifest, indent=2) + "\n")

    cached: dict[int, np.ndarray] = {}
    for s in range(num_shards):
        path = cache / f"shard_{s:05d}.npy"
        rows = len(order[s * shard_size:(s + 1) * shard_size])
        if path.exists():
            arr = np.load(path)
            if _valid_shard(arr, rows, dim):
                cached[s] = arr
    if require_cached and len(cached) < num_shards:
        raise RuntimeError(f"require_cached: only {len(cached)}/{num_shards} shards are cached in {cache}")

    verification = None
    if cached:
        check = _spot_check(encode, texts, cached, order, shard_size, verify_sample, verify_seed)
        passed = check["max_abs_diff"] <= verify_max_abs_diff
        verification = {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "method": ("legacy manifest without content hash: all other manifest fields match; "
                                   "fixed-seed re-encode sample compared with cached rows") if legacy else
                                  "manifest corpus_sha256 equals sha256 of current ids+texts; "
                                  "fixed-seed re-encode sample compared with cached rows",
                        "corpus_sha256": manifest["corpus_sha256"], "data_revision": meta["data_revision"],
                        "shards_checked": sorted(cached), "max_abs_diff_allowed": verify_max_abs_diff,
                        **check, "passed": passed}
        with open(cache / "verification.jsonl", "a") as f:
            f.write(json.dumps(verification) + "\n")
        log(f"cache check: {check} -> {'PASS' if passed else 'FAIL'}")
        if not passed:
            raise ValueError(f"cached embeddings in {cache} do not match these document contents")
        if legacy:
            os.replace(mpath, cache / "manifest.legacy.json")
            mpath.write_text(json.dumps(manifest, indent=2) + "\n")
            log("legacy manifest kept as manifest.legacy.json; manifest.json now records the verified texts")
    elif legacy:
        raise ValueError(f"{mpath} is a legacy manifest with no valid shards to verify; delete the cache dir")

    out = np.empty((n, dim), dtype=np.float32)
    encoded_docs, encode_s, reused = 0, 0.0, 0
    for s in range(num_shards):
        idx = order[s * shard_size:(s + 1) * shard_size]
        path = cache / f"shard_{s:05d}.npy"
        emb = cached.pop(s, None)
        if emb is not None:
            reused += 1
            log(f"shard {s + 1}/{num_shards}: cached ({len(idx)} docs)")
        else:
            t = time.perf_counter()
            emb = np.asarray(encode([texts[i] for i in idx]), dtype=np.float32)
            if not _valid_shard(emb, len(idx), dim):
                raise ValueError(f"shard {s}: invalid embeddings, shape {emb.shape}")
            tmp = path.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                np.save(f, emb)
            os.replace(tmp, path)
            dt = time.perf_counter() - t
            encode_s += dt
            encoded_docs += len(idx)
            rate = encoded_docs / encode_s
            remaining = n - (s + 1) * shard_size
            log(f"shard {s + 1}/{num_shards}: {len(idx)} docs in {dt:.1f}s ({len(idx) / dt:.0f} docs/s), "
                f"session avg {rate:.0f} docs/s, ETA {max(remaining, 0) / rate / 60:.1f} min")
        if after_shard:
            after_shard()
        out[idx] = emb
    stats = {"num_shards": num_shards, "shards_reused": reused, "docs_encoded_this_session": encoded_docs,
             "encode_s_this_session": encode_s, "cache_dir": str(cache),
             "corpus_sha256": manifest["corpus_sha256"], "cache_verification": verification}
    return out, stats


def cosine_scores(query_emb: np.ndarray, doc_emb: np.ndarray) -> np.ndarray:
    from sklearn.metrics.pairwise import cosine_similarity

    return cosine_similarity(query_emb, doc_emb)  # as in BRIGHT


def token_lengths(model, texts: Sequence[str], chunk: int = 10000) -> np.ndarray:
    """Untruncated token counts including special tokens (what max_seq_length cuts)."""
    lengths = []
    for i in range(0, len(texts), chunk):
        enc = model.tokenizer(list(texts[i:i + chunk]), add_special_tokens=True, truncation=False)
        lengths.extend(len(x) for x in enc["input_ids"])
    return np.array(lengths)
