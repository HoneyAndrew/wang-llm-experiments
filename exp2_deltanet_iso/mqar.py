"""Synthetic Multi-Query Associative Recall (MQAR) generator & evaluator.

Supports 32 / 64 / 128 KV pairs within seq_len <= 2048 (with strict inter-chunk
separation between stored KV pairs and recall queries so local intra-chunk
attention cannot cheat).

Evaluates BOTH:
  1. Zero-shot in-context associative recall (top-1 full-vocab accuracy,
     restricted M-way in-context value accuracy, and value-position NLL).
  2. Lightweight MQAR adaptation probe (short finetune on disjoint KV pairs
     with original model weights preserved untouched via state-dict clone).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .model import GatedDeltaNetLM


@dataclass
class MQARBatch:
    """Single synthetic MQAR batch with explicit query-value mask & candidate set."""

    input_ids: torch.Tensor  # [B, T] int64
    targets: torch.Tensor  # [B, T] int64 (-100 everywhere except queried value positions)
    query_positions: torch.Tensor  # [B, Q] int64 positions in input_ids whose next token is target
    query_values: torch.Tensor  # [B, Q] int64 ground-truth value token IDs
    candidate_values: torch.Tensor  # [B, M] int64 all M values stored in this sequence


def generate_mqar_batch(
    vocab_size: int,
    seq_len: int = 2048,
    num_kv_pairs: int = 64,
    batch_size: int = 16,
    num_queries: Optional[int] = None,
    seed: int = 1337,
    device: str | torch.device = "cpu",
    use_delimiter: bool = True,
) -> MQARBatch:
    """Generate a deterministic synthetic MQAR batch within seq_len.

    Sequence layout (length T + 1 tokens sliced to input_ids=seq[:-1], targets=seq[1:]):
      [KV prefix] + [random filler / distractor gap] + [shuffled query-value suffix]

    With use_delimiter=True (default):
      - Each KV pair uses 3 tokens: (key_i, SEP, val_i)
      - Each query uses 3 tokens:   (key_q, SEP, val_q)
      - Target is active ONLY at the SEP position predicting val_q.
      - Requires 6 * M + 1 <= seq_len + 1 (at M=128, 768 tokens << 2048, leaving
        1,280 filler tokens = 10 full 128-token chunks of separation!).
    With use_delimiter=False (compact mode for tiny seq_len):
      - Each KV pair uses 2 tokens: (key_i, val_i)
      - Each query uses 2 tokens:   (key_q, val_q)
      - Target is active ONLY at the key_q position predicting val_q.

    Token ID reservations (safe for both V=512 tiny_cpu and V=32768 scale_62m):
      - ID 2: SEP delimiter token ("->")
      - IDs [16, vocab_size // 2): key & value pool (unique keys per sequence!)
      - IDs [vocab_size // 2, vocab_size): disjoint filler / distractor token pool
        (guarantees distractors never accidentally collide with active keys!).
    """
    M = num_kv_pairs
    Q = M if num_queries is None else min(num_queries, M)
    stride = 3 if use_delimiter else 2

    needed_tokens = M * stride + Q * stride
    if needed_tokens > seq_len + 1:
        # Automatically fall back to compact 2-token stride if seq_len is tight
        if use_delimiter and (2 * M + 2 * Q <= seq_len + 1):
            use_delimiter = False
            stride = 2
            needed_tokens = 2 * M + 2 * Q
        else:
            raise ValueError(
                f"Cannot fit num_kv_pairs={M} and num_queries={Q} in seq_len={seq_len} "
                f"(needs >= {needed_tokens} tokens)."
            )

    sep_id = 2
    kv_pool_start = 16
    kv_pool_end = max(kv_pool_start + 2 * M + 4, vocab_size // 2)
    if kv_pool_end >= vocab_size:
        kv_pool_end = vocab_size
    kv_pool_size = kv_pool_end - kv_pool_start
    if kv_pool_size < 2 * M:
        raise ValueError(
            f"vocab_size={vocab_size} too small for {M} disjoint KV pairs."
        )

    filler_start = kv_pool_end if kv_pool_end < vocab_size - 4 else kv_pool_start
    filler_end = vocab_size

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    total_len = seq_len + 1
    gap_len = total_len - needed_tokens

    seqs = torch.empty((batch_size, total_len), dtype=torch.long)
    targets = torch.full((batch_size, seq_len), -100, dtype=torch.long)
    query_positions = torch.empty((batch_size, Q), dtype=torch.long)
    query_values = torch.empty((batch_size, Q), dtype=torch.long)
    candidate_values = torch.empty((batch_size, M), dtype=torch.long)

    for b in range(batch_size):
        perm = torch.randperm(kv_pool_size, generator=gen)[: 2 * M] + kv_pool_start
        keys = perm[:M]
        vals = perm[M : 2 * M]
        candidate_values[b] = vals

        pos = 0
        # 1. Write KV prefix
        for i in range(M):
            seqs[b, pos] = keys[i]
            if use_delimiter:
                seqs[b, pos + 1] = sep_id
                seqs[b, pos + 2] = vals[i]
            else:
                seqs[b, pos + 1] = vals[i]
            pos += stride

        # 2. Write distractor gap spanning multiple chunks
        if gap_len > 0:
            seqs[b, pos : pos + gap_len] = torch.randint(
                filler_start, filler_end, (gap_len,), generator=gen
            )
            pos += gap_len

        # 3. Write shuffled query suffix
        q_order = torch.randperm(M, generator=gen)[:Q]
        for j in range(Q):
            idx = int(q_order[j].item())
            k_q = keys[idx]
            v_q = vals[idx]
            seqs[b, pos] = k_q
            if use_delimiter:
                seqs[b, pos + 1] = sep_id
                seqs[b, pos + 2] = v_q
                pred_pos = pos + 1  # input_ids[pred_pos] == SEP -> target is seqs[pos + 2] == v_q
            else:
                seqs[b, pos + 1] = v_q
                pred_pos = pos  # input_ids[pred_pos] == k_q -> target is seqs[pos + 1] == v_q
            targets[b, pred_pos] = v_q
            query_positions[b, j] = pred_pos
            query_values[b, j] = v_q
            pos += stride

    return MQARBatch(
        input_ids=seqs[:, :-1].to(device),
        targets=targets.to(device),
        query_positions=query_positions.to(device),
        query_values=query_values.to(device),
        candidate_values=candidate_values.to(device),
    )


@torch.no_grad()
def _score_mqar_batches(
    model: GatedDeltaNetLM,
    batches: List[MQARBatch],
    amp_dtype: Optional[torch.dtype] = None,
) -> Dict[str, float]:
    """Compute exact top-1 accuracy, restricted M-way accuracy, and value NLL."""
    was_training = model.training
    model.eval()

    total_correct_top1 = 0
    total_correct_mway = 0
    total_nll = 0.0
    total_queries = 0

    lm_w = model.lm_head_weight
    use_amp = amp_dtype is not None and next(model.parameters()).is_cuda

    try:
        for batch in batches:
            with torch.amp.autocast(
                device_type="cuda" if use_amp else "cpu",
                dtype=amp_dtype or torch.float32,
                enabled=use_amp,
            ):
                out = model(batch.input_ids, return_keys=False)

            B, Q = batch.query_positions.shape
            D = out.hidden.shape[-1]
            # Gather hidden states ONLY at the Q query positions: [B, Q, D] (tiny VRAM!)
            gather_idx = batch.query_positions.unsqueeze(-1).expand(B, Q, D)
            q_hidden = torch.gather(out.hidden, dim=1, index=gather_idx).float()  # [B, Q, D]

            # Project only the Q queried positions to vocab logits: [B, Q, V]
            q_logits = F.linear(q_hidden, lm_w.float())  # [B, Q, V]

            # 1. Full-vocab top-1 accuracy
            preds = q_logits.argmax(dim=-1)
            total_correct_top1 += int((preds == batch.query_values).sum().item())

            # 2. Value-position cross-entropy NLL
            nll = F.cross_entropy(
                q_logits.reshape(-1, q_logits.shape[-1]),
                batch.query_values.reshape(-1),
                reduction="sum",
            )
            total_nll += float(nll.item())

            # 3. Restricted M-way candidate accuracy (choosing among the M stored context values)
            # Gather logits at candidate_values [B, M] -> [B, Q, M]
            cand_idx = batch.candidate_values.unsqueeze(1).expand(B, Q, -1)
            cand_logits = torch.gather(q_logits, dim=-1, index=cand_idx)
            best_cand_slot = cand_logits.argmax(dim=-1)  # [B, Q]
            chosen_vals = torch.gather(batch.candidate_values, dim=1, index=best_cand_slot)
            total_correct_mway += int((chosen_vals == batch.query_values).sum().item())

            total_queries += B * Q
    finally:
        if was_training:
            model.train()

    denom = max(total_queries, 1)
    return {
        "top1_acc": total_correct_top1 / denom,
        "mway_acc": total_correct_mway / denom,
        "value_nll": total_nll / denom,
        "num_queries": total_queries,
    }


def _run_mqar_finetune_probe(
    model: GatedDeltaNetLM,
    num_kv_pairs: int,
    seq_len: int,
    eval_batches: List[MQARBatch],
    finetune_steps: int = 60,
    batch_size: int = 8,
    lr: float = 3e-4,
    seed: int = 9001,
    amp_dtype: Optional[torch.dtype] = None,
) -> Dict[str, float]:
    """Run lightweight MQAR adaptation on a deep clone without mutating original model."""
    device = next(model.parameters()).device
    probe_model = copy.deepcopy(model).to(device)
    probe_model.train()

    optimizer = torch.optim.AdamW(probe_model.parameters(), lr=lr, weight_decay=0.01)
    use_amp = amp_dtype is not None and device.type == "cuda"

    for step in range(finetune_steps):
        train_batch = generate_mqar_batch(
            vocab_size=probe_model.config.vocab_size,
            seq_len=seq_len,
            num_kv_pairs=num_kv_pairs,
            batch_size=batch_size,
            seed=seed + step * 17,
            device=device,
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type="cuda" if use_amp else "cpu",
            dtype=amp_dtype or torch.float32,
            enabled=use_amp,
        ):
            out = probe_model(train_batch.input_ids, return_keys=False)
            B, Q = train_batch.query_positions.shape
            D = out.hidden.shape[-1]
            gather_idx = train_batch.query_positions.unsqueeze(-1).expand(B, Q, D)
            q_hidden = torch.gather(out.hidden, dim=1, index=gather_idx).float()
            q_logits = F.linear(q_hidden, probe_model.lm_head_weight.float())
            loss = F.cross_entropy(
                q_logits.reshape(-1, q_logits.shape[-1]),
                train_batch.query_values.reshape(-1),
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(probe_model.parameters(), 1.0)
        optimizer.step()

    metrics = _score_mqar_batches(probe_model, eval_batches, amp_dtype=amp_dtype)
    del probe_model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics


def evaluate_mqar(
    model: GatedDeltaNetLM,
    num_kv_pairs_list: Iterable[int] = (32, 64, 128),
    seq_len: Optional[int] = None,
    num_eval_batches: int = 8,
    batch_size: int = 8,
    seed: int = 4242,
    run_finetune_probe: bool = False,
    finetune_steps: int = 60,
    finetune_lr: float = 3e-4,
    amp_dtype: Optional[torch.dtype] = None,
) -> Dict[str, Dict[str, float]]:
    """Evaluate pretrained model on synthetic MQAR across KV counts (32/64/128).

    Returns a dictionary keyed by `kv_{M}` containing zero-shot metrics
    (`zs_top1_acc`, `zs_mway_acc`, `zs_value_nll`) and, if `run_finetune_probe=True`,
    lightweight adaptation probe metrics (`ft_top1_acc`, `ft_mway_acc`, `ft_value_nll`).
    """
    device = next(model.parameters()).device
    eval_seq_len = min(seq_len or model.config.max_seq_len, model.config.max_seq_len)
    results: Dict[str, Dict[str, float]] = {}

    for kv_count in num_kv_pairs_list:
        eval_batches = [
            generate_mqar_batch(
                vocab_size=model.config.vocab_size,
                seq_len=eval_seq_len,
                num_kv_pairs=kv_count,
                batch_size=batch_size,
                seed=seed + kv_count * 1000 + b_idx,
                device=device,
            )
            for b_idx in range(num_eval_batches)
        ]

        zs = _score_mqar_batches(model, eval_batches, amp_dtype=amp_dtype)
        entry: Dict[str, float] = {
            "zs_top1_acc": zs["top1_acc"],
            "zs_mway_acc": zs["mway_acc"],
            "zs_value_nll": zs["value_nll"],
            "num_queries": float(zs["num_queries"]),
        }

        if run_finetune_probe:
            ft = _run_mqar_finetune_probe(
                model=model,
                num_kv_pairs=kv_count,
                seq_len=eval_seq_len,
                eval_batches=eval_batches,
                finetune_steps=finetune_steps,
                batch_size=batch_size,
                lr=finetune_lr,
                seed=seed + 500_000 + kv_count * 1000,
                amp_dtype=amp_dtype,
            )
            entry["ft_top1_acc"] = ft["top1_acc"]
            entry["ft_mway_acc"] = ft["mway_acc"]
            entry["ft_value_nll"] = ft["value_nll"]

        results[f"kv_{kv_count}"] = entry

    return results
