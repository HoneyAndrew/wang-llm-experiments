"""FineWeb-Edu 32k BPE staging, synthetic shard creation, and deterministic memmap loading."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

MAX_FINEWEB_VOCAB_SIZE = 32768
FALLBACK_32K_TOKENIZERS: Tuple[str, ...] = (
    "unsloth/mistral-7b-v0.1",
    "unsloth/mistral-7b-v0.3",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "NousResearch/Llama-2-7b-hf",
)


def _require_numpy() -> None:
    if np is None:
        raise ImportError("NumPy is required for shared.data operations.")


def _require_torch() -> None:
    if torch is None:
        raise ImportError("PyTorch is required for TokenShardLoader.")


def _sha256_file(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}.{time.time_ns()}"
    try:
        shutil.copy2(src, tmp)
        try:
            with open(tmp, "rb") as f:
                os.fsync(f.fileno())
        except OSError:
            pass
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _check_existing_shards(
    shard_dir: Path,
    train_tokens: int,
    val_tokens: int,
    tokenizer_name: str,
    seed: int,
    verify_sha256: bool = True,
) -> Optional[Dict[str, Any]]:
    """Return meta dict if shard_dir contains intact matching shards, else None."""
    meta_path = shard_dir / "meta.json"
    train_path = shard_dir / "train.bin"
    val_path = shard_dir / "val.bin"
    if not (meta_path.is_file() and train_path.is_file() and val_path.is_file()):
        return None

    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None

    required = {
        "vocab_size",
        "train_tokens",
        "val_tokens",
        "bytes_per_token",
        "tokenizer_name",
        "val_sha256",
        "train_sha256",
    }
    if not required.issubset(meta.keys()):
        return None

    if int(meta["train_tokens"]) != int(train_tokens):
        return None
    if int(meta["val_tokens"]) != int(val_tokens):
        return None
    if int(meta["vocab_size"]) > MAX_FINEWEB_VOCAB_SIZE or int(meta["vocab_size"]) <= 0:
        return None
    if meta.get("seed") is not None and int(meta["seed"]) != int(seed):
        return None

    tok_matches = (
        meta.get("tokenizer_name") == tokenizer_name
        or meta.get("requested_tokenizer_name") == tokenizer_name
    )
    if not tok_matches:
        return None

    if train_path.stat().st_size != int(train_tokens) * 2:
        return None
    if val_path.stat().st_size != int(val_tokens) * 2:
        return None

    if verify_sha256:
        if _sha256_file(val_path) != meta["val_sha256"]:
            return None
        if _sha256_file(train_path) != meta["train_sha256"]:
            return None

    return meta


def _load_32k_tokenizer(tokenizer_name: str) -> Tuple[Any, str, int]:
    """Load requested <=32768-vocab BPE tokenizer with ungated 32k fallbacks."""
    from transformers import AutoTokenizer

    candidates: List[str] = [tokenizer_name]
    for fb in FALLBACK_32K_TOKENIZERS:
        if fb not in candidates:
            candidates.append(fb)

    last_exc: Optional[Exception] = None
    for idx, name in enumerate(candidates):
        try:
            tok = AutoTokenizer.from_pretrained(name, use_fast=True)
        except Exception as exc:
            last_exc = exc
            if idx == 0:
                print(
                    f"[shared.data] Could not load tokenizer '{name}' ({type(exc).__name__}: {exc}); "
                    f"trying ungated 32k BPE fallbacks..."
                )
            continue

        vocab_size = max(int(getattr(tok, "vocab_size", 0)), len(tok))
        if vocab_size <= 0 or vocab_size > MAX_FINEWEB_VOCAB_SIZE:
            msg = (
                f"Tokenizer '{name}' has vocab_size={vocab_size}, which exceeds "
                f"the strict <= {MAX_FINEWEB_VOCAB_SIZE} limit."
            )
            if idx == 0:
                # Caller explicitly requested a >32k tokenizer that successfully loaded.
                raise ValueError(msg)
            last_exc = ValueError(msg)
            continue

        # Silence >model_max_length warnings during long-document streaming tokenization.
        tok.model_max_length = 10**9
        return tok, name, vocab_size

    raise RuntimeError(
        f"Failed to load any <= {MAX_FINEWEB_VOCAB_SIZE}-vocab tokenizer "
        f"(tried {candidates}): {last_exc}"
    )


def _iter_fineweb_docs() -> Iterable[str]:
    """Stream raw text documents from HuggingFaceFW/fineweb-edu (sample-10BT)."""
    from datasets import load_dataset

    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )
    for row in ds:
        text = row.get("text")
        if isinstance(text, str) and text.strip():
            yield text


def _is_val_document(text_bytes: bytes, seed_prefix: bytes, val_prob: float) -> bool:
    """Deterministically route a document to val vs train based on content hash."""
    digest = hashlib.blake2b(seed_prefix + text_bytes, digest_size=8).digest()
    u = int.from_bytes(digest, "little") / float(1 << 64)
    return u < val_prob


def _tokenize_batch(tokenizer: Any, texts: List[str]) -> List[List[int]]:
    """Batch-tokenize texts cleanly without special tokens."""
    if not texts:
        return []
    encoded = tokenizer(
        texts,
        add_special_tokens=False,
        return_attention_mask=False,
        return_token_type_ids=False,
    )
    return encoded["input_ids"]


def stage_fineweb_edu(
    data_dir: Union[str, os.PathLike] = "/content/data",
    train_tokens: int = 300_000_000,
    val_tokens: int = 10_485_760,
    tokenizer_name: str = "mistralai/Mistral-7B-v0.1",
    seed: int = 1337,
    drive_cache_dir: Optional[Union[str, os.PathLike]] = None,
) -> Dict[str, Any]:
    """Stage strictly disjoint uint16 FineWeb-Edu train.bin / val.bin shards and meta.json.

    Uses deterministic content-hash routing so identical documents always hash to the
    same split (eliminating duplicate leakage) and asserts zero document overlap between
    val and train. Computes exact ``bytes_per_token`` over ``val.bin`` for true BPB.
    If matching shards already exist in ``data_dir`` or ``drive_cache_dir``, reuses
    them without re-tokenizing.
    """
    _require_numpy()

    if train_tokens <= 0 or val_tokens <= 0:
        raise ValueError(
            f"train_tokens ({train_tokens}) and val_tokens ({val_tokens}) must be positive"
        )

    local_dir = Path(data_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(drive_cache_dir) if drive_cache_dir is not None else None

    # 1. Reuse intact local SSD shards if already staged
    local_meta = _check_existing_shards(
        local_dir, train_tokens, val_tokens, tokenizer_name, seed, verify_sha256=True
    )
    if local_meta is not None:
        if cache_dir is not None:
            cache_meta = _check_existing_shards(
                cache_dir,
                train_tokens,
                val_tokens,
                tokenizer_name,
                seed,
                verify_sha256=False,
            )
            if cache_meta is None:
                cache_dir.mkdir(parents=True, exist_ok=True)
                _atomic_copy_file(local_dir / "val.bin", cache_dir / "val.bin")
                _atomic_copy_file(local_dir / "train.bin", cache_dir / "train.bin")
                _atomic_write_json(cache_dir / "meta.json", local_meta)
        result = dict(local_meta)
        result["train_path"] = str(local_dir / "train.bin")
        result["val_path"] = str(local_dir / "val.bin")
        return result

    # 2. Reuse verified shards from Drive cache if available (single FUSE read + local SHA-256 check)
    if cache_dir is not None:
        cache_meta = _check_existing_shards(
            cache_dir, train_tokens, val_tokens, tokenizer_name, seed, verify_sha256=False
        )
        if cache_meta is not None:
            _atomic_copy_file(cache_dir / "val.bin", local_dir / "val.bin")
            _atomic_copy_file(cache_dir / "train.bin", local_dir / "train.bin")
            if (
                _sha256_file(local_dir / "val.bin") == cache_meta["val_sha256"]
                and _sha256_file(local_dir / "train.bin") == cache_meta["train_sha256"]
            ):
                _atomic_write_json(local_dir / "meta.json", cache_meta)
                result = dict(cache_meta)
                result["train_path"] = str(local_dir / "train.bin")
                result["val_path"] = str(local_dir / "val.bin")
                return result
            # Corrupt cached copy: clean up local artifacts before falling back to streaming
            (local_dir / "val.bin").unlink(missing_ok=True)
            (local_dir / "train.bin").unlink(missing_ok=True)

    # 3. Stream & tokenize fresh shards
    tokenizer, resolved_tokenizer_name, vocab_size = _load_32k_tokenizer(tokenizer_name)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        eos_id = int(eos_id)
        if not (0 <= eos_id < vocab_size):
            raise ValueError(f"Invalid eos_token_id={eos_id} for vocab_size={vocab_size}")

    # Choose val routing probability so val.bin and train.bin finish near the same point
    raw_val_frac = float(val_tokens) / float(train_tokens + val_tokens)
    if val_tokens <= train_tokens:
        val_prob = min(0.5, max(0.05, raw_val_frac * 1.25))
    else:
        val_prob = min(0.95, max(0.05, raw_val_frac))

    seed_prefix = f"fineweb-edu-split-v1:{seed}:".encode("utf-8")

    val_tmp = local_dir / f".val.bin.tmp.{os.getpid()}.{time.time_ns()}"
    train_tmp = local_dir / f".train.bin.tmp.{os.getpid()}.{time.time_ns()}"
    val_mm = np.memmap(val_tmp, dtype=np.uint16, mode="w+", shape=(val_tokens,))
    train_mm = np.memmap(train_tmp, dtype=np.uint16, mode="w+", shape=(train_tokens,))

    val_pos = 0
    train_pos = 0
    val_utf8_bytes = 0
    val_docs = 0
    train_docs = 0
    val_doc_hashes: set[bytes] = set()
    train_doc_hashes: set[bytes] = set()

    doc_batch_size = 256
    pending_texts: List[str] = []
    pending_bytes: List[bytes] = []
    pending_hashes: List[bytes] = []
    pending_is_val: List[bool] = []

    def _flush_pending() -> None:
        nonlocal val_pos, train_pos, val_utf8_bytes, val_docs, train_docs
        if not pending_texts:
            return
        token_lists = _tokenize_batch(tokenizer, pending_texts)
        for text_bytes, content_hash, is_val, toks in zip(
            pending_bytes, pending_hashes, pending_is_val, token_lists
        ):
            if not toks:
                continue
            if eos_id is not None:
                toks = list(toks) + [eos_id]

            arr = np.asarray(toks, dtype=np.int64)
            if arr.min() < 0 or arr.max() >= vocab_size:
                raise ValueError(
                    f"Token ID out of bounds [0, {vocab_size}): "
                    f"min={int(arr.min())}, max={int(arr.max())}"
                )
            arr_u16 = arr.astype(np.uint16)

            if is_val:
                if val_pos >= val_tokens:
                    continue
                rem = val_tokens - val_pos
                if len(arr_u16) <= rem:
                    val_mm[val_pos : val_pos + len(arr_u16)] = arr_u16
                    val_pos += len(arr_u16)
                    val_utf8_bytes += len(text_bytes)
                else:
                    sliced = arr_u16[:rem]
                    val_mm[val_pos : val_pos + rem] = sliced
                    val_pos += rem
                    decoded_tail = tokenizer.decode(
                        sliced.tolist(), skip_special_tokens=True
                    )
                    val_utf8_bytes += len(decoded_tail.encode("utf-8"))
                val_doc_hashes.add(content_hash)
                val_docs += 1
            else:
                if train_pos >= train_tokens:
                    continue
                if content_hash in val_doc_hashes:
                    continue
                rem = train_tokens - train_pos
                take = min(len(arr_u16), rem)
                train_mm[train_pos : train_pos + take] = arr_u16[:take]
                train_pos += take
                train_doc_hashes.add(content_hash)
                train_docs += 1

            if val_pos >= val_tokens and train_pos >= train_tokens:
                break

        pending_texts.clear()
        pending_bytes.clear()
        pending_hashes.clear()
        pending_is_val.clear()

    try:
        for text in _iter_fineweb_docs():
            if val_pos >= val_tokens and train_pos >= train_tokens:
                break
            text_bytes = text.encode("utf-8")
            is_val = _is_val_document(text_bytes, seed_prefix, val_prob)
            # Skip tokenizing docs belonging to a split that is already full
            if is_val and val_pos >= val_tokens:
                continue
            if (not is_val) and train_pos >= train_tokens:
                continue

            content_hash = hashlib.blake2b(text_bytes, digest_size=16).digest()
            if (not is_val) and (content_hash in val_doc_hashes):
                continue

            pending_texts.append(text)
            pending_bytes.append(text_bytes)
            pending_hashes.append(content_hash)
            pending_is_val.append(is_val)

            if len(pending_texts) >= doc_batch_size:
                _flush_pending()

        if val_pos < val_tokens or train_pos < train_tokens:
            _flush_pending()

        if val_pos < val_tokens or train_pos < train_tokens:
            raise RuntimeError(
                f"Document stream exhausted before filling requested shards: "
                f"val={val_pos}/{val_tokens}, train={train_pos}/{train_tokens}"
            )

        # Explicit zero document overlap verification
        overlap = val_doc_hashes.intersection(train_doc_hashes)
        if overlap:
            raise RuntimeError(
                f"Train/val leakage check failed: {len(overlap)} overlapping documents!"
            )

        val_mm.flush()
        train_mm.flush()
        del val_mm
        del train_mm

        val_sha256 = _sha256_file(val_tmp)
        train_sha256 = _sha256_file(train_tmp)

        val_dst = local_dir / "val.bin"
        train_dst = local_dir / "train.bin"
        os.replace(val_tmp, val_dst)
        os.replace(train_tmp, train_dst)
    except Exception:
        try:
            del val_mm
        except UnboundLocalError:
            pass
        try:
            del train_mm
        except UnboundLocalError:
            pass
        val_tmp.unlink(missing_ok=True)
        train_tmp.unlink(missing_ok=True)
        raise

    bytes_per_token = float(val_utf8_bytes) / float(val_tokens)
    if bytes_per_token <= 0.0:
        raise RuntimeError(
            f"Computed invalid bytes_per_token={bytes_per_token} on val.bin"
        )

    meta: Dict[str, Any] = {
        "vocab_size": int(vocab_size),
        "train_tokens": int(train_tokens),
        "val_tokens": int(val_tokens),
        "bytes_per_token": bytes_per_token,
        "tokenizer_name": resolved_tokenizer_name,
        "requested_tokenizer_name": tokenizer_name,
        "val_sha256": val_sha256,
        "train_sha256": train_sha256,
        "seed": int(seed),
        "val_docs": int(val_docs),
        "train_docs": int(train_docs),
        "val_utf8_bytes": int(val_utf8_bytes),
        "zero_overlap_verified": True,
    }
    _atomic_write_json(local_dir / "meta.json", meta)

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        _atomic_copy_file(local_dir / "val.bin", cache_dir / "val.bin")
        _atomic_copy_file(local_dir / "train.bin", cache_dir / "train.bin")
        _atomic_write_json(cache_dir / "meta.json", meta)

    result = dict(meta)
    result["train_path"] = str(local_dir / "train.bin")
    result["val_path"] = str(local_dir / "val.bin")
    return result


def create_synthetic_shards(
    data_dir: Union[str, os.PathLike],
    train_tokens: int = 200_000,
    val_tokens: int = 50_000,
    vocab_size: int = 32768,
    bytes_per_token: float = 3.8,
    seed: int = 1337,
) -> Dict[str, Any]:
    """Build deterministic synthetic uint16 train.bin, val.bin, and meta.json for CPU tests."""
    _require_numpy()

    if train_tokens <= 0 or val_tokens <= 0:
        raise ValueError(
            f"train_tokens ({train_tokens}) and val_tokens ({val_tokens}) must be positive"
        )
    if not (1 <= vocab_size <= 65535):
        raise ValueError(f"vocab_size must be in [1, 65535] for uint16, got {vocab_size}")
    if bytes_per_token <= 0.0:
        raise ValueError(f"bytes_per_token must be positive, got {bytes_per_token}")

    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_u64 = int(seed) & ((1 << 64) - 1)
    train_rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed_u64, 0])))
    val_rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed_u64, 1])))

    train_arr = train_rng.integers(0, vocab_size, size=train_tokens, dtype=np.uint16)
    val_arr = val_rng.integers(0, vocab_size, size=val_tokens, dtype=np.uint16)

    train_path = out_dir / "train.bin"
    val_path = out_dir / "val.bin"
    train_tmp = out_dir / f".train.bin.tmp.{os.getpid()}.{time.time_ns()}"
    val_tmp = out_dir / f".val.bin.tmp.{os.getpid()}.{time.time_ns()}"

    try:
        train_arr.tofile(train_tmp)
        val_arr.tofile(val_tmp)
        train_sha256 = _sha256_file(train_tmp)
        val_sha256 = _sha256_file(val_tmp)
        os.replace(train_tmp, train_path)
        os.replace(val_tmp, val_path)
    except Exception:
        train_tmp.unlink(missing_ok=True)
        val_tmp.unlink(missing_ok=True)
        raise

    meta: Dict[str, Any] = {
        "vocab_size": int(vocab_size),
        "train_tokens": int(train_tokens),
        "val_tokens": int(val_tokens),
        "bytes_per_token": float(bytes_per_token),
        "tokenizer_name": "synthetic",
        "val_sha256": val_sha256,
        "train_sha256": train_sha256,
        "seed": int(seed),
    }
    _atomic_write_json(out_dir / "meta.json", meta)

    result = dict(meta)
    result["train_path"] = str(train_path)
    result["val_path"] = str(val_path)
    return result


class TokenShardLoader:
    """Deterministic uint16 memmap batch loader with exact common-seed parity and resume.

    Partitions the shard into non-overlapping blocks of ``seq_len`` tokens (each needing
    ``seq_len + 1`` contiguous tokens for ``(x, y)`` next-token targets) and generates a
    deterministic per-epoch permutation keyed by ``(seed, epoch)``.
    """

    def __init__(
        self,
        bin_path: Union[str, os.PathLike],
        batch_size: int,
        seq_len: int,
        seed: int = 1337,
        device: Union[str, "torch.device"] = "cpu",
        shuffle: bool = True,
    ) -> None:
        _require_numpy()
        _require_torch()

        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {seq_len}")

        self.bin_path = Path(bin_path)
        if not self.bin_path.is_file():
            raise FileNotFoundError(f"Token shard not found: {self.bin_path}")

        file_bytes = self.bin_path.stat().st_size
        if file_bytes % 2 != 0:
            raise ValueError(
                f"uint16 shard file size must be even, got {file_bytes} bytes: {self.bin_path}"
            )

        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.seed = int(seed)
        self.device = torch.device(device)
        self.shuffle = bool(shuffle)

        self._data = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        self.num_tokens = int(self._data.shape[0])
        self.num_blocks = (self.num_tokens - 1) // self.seq_len
        self.num_batches = self.num_blocks // self.batch_size

        if self.num_batches <= 0:
            raise ValueError(
                f"Shard {self.bin_path} has {self.num_tokens} tokens, which is too small "
                f"for batch_size={self.batch_size}, seq_len={self.seq_len} "
                f"(need at least {self.batch_size * self.seq_len + 1} tokens)."
            )

        self._step = 0
        self._cached_epoch: Optional[int] = None
        self._cached_order: Optional[Any] = None

    @property
    def step(self) -> int:
        return self._step

    def __len__(self) -> int:
        return self.num_batches

    def set_step(self, step: int) -> None:
        step_int = int(step)
        if step_int < 0:
            raise ValueError(f"step must be non-negative, got {step}")
        self._step = step_int

    def _get_epoch_order(self, epoch: int):
        if self._cached_epoch == epoch and self._cached_order is not None:
            return self._cached_order
        if not self.shuffle:
            order = np.arange(self.num_blocks, dtype=np.int64)
        else:
            seed_u64 = self.seed & ((1 << 64) - 1)
            rng = np.random.Generator(
                np.random.PCG64(np.random.SeedSequence([seed_u64, int(epoch)]))
            )
            order = rng.permutation(self.num_blocks).astype(np.int64, copy=False)
        self._cached_epoch = epoch
        self._cached_order = order
        return order

    def get_batch(self, step: int) -> Tuple["torch.Tensor", "torch.Tensor"]:
        """Fetch deterministic (x, y) int64 tensors of shape [B, T] for a given step."""
        step_int = int(step)
        if step_int < 0:
            raise ValueError(f"step must be non-negative, got {step}")

        epoch = step_int // self.num_batches
        batch_idx = step_int % self.num_batches
        order = self._get_epoch_order(epoch)

        lo = batch_idx * self.batch_size
        hi = lo + self.batch_size
        starts = order[lo:hi] * self.seq_len

        buf = np.empty((self.batch_size, self.seq_len + 1), dtype=np.int64)
        span = self.seq_len + 1
        for i, start in enumerate(starts):
            s = int(start)
            buf[i] = self._data[s : s + span]

        buf_t = torch.from_numpy(buf)
        x = buf_t[:, :-1].contiguous()
        y = buf_t[:, 1:].contiguous()

        if self.device.type == "cuda":
            x = x.pin_memory().to(self.device, non_blocking=True)
            y = y.pin_memory().to(self.device, non_blocking=True)
        elif self.device.type != "cpu":
            x = x.to(self.device)
            y = y.to(self.device)

        return x, y

    def next_batch(self) -> Tuple["torch.Tensor", "torch.Tensor"]:
        """Return the next (x, y) int64 batch of shape [B, T] and advance step by 1."""
        batch = self.get_batch(self._step)
        self._step += 1
        return batch

    def __iter__(self):
        for s in range(self.num_batches):
            yield self.get_batch(s)
