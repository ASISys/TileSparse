# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Streaming LLM Sparse Attention Implementation

This module implements streaming LLM attention, which attends only to:
1. Critical tokens: the first `page_size` tokens (1 page at the start)
2. Recent tokens: the last `key_top_count` tokens (sliding window)

All tokens in between are masked out (set to -inf before softmax).

Unlike sparse_qk attention, streaming LLM does NOT need to compute QK scores
to determine which tokens to attend to — the selection is purely position-based.
This makes it significantly cheaper: no page digest computation, no page score
estimation, just a simple mask creation based on sequence position.

Only `key_top_count` from SparseConfig is meaningful for streaming LLM attention.
Other sparse parameters (critical_top_count, ambient_head_count) are ignored.

Mask Structure (per batch item with seq_len L):
----------------------------------------------
  [0, page_size)          → critical region (always kept)
  [page_size, window_start) → masked out (-inf)
  [window_start, L)       → recent window (always kept)

  where window_start = max(page_size, L - key_top_count)

Special case: if seq_len <= page_size + key_top_count, everything is attended to
(no masking needed — critical and window overlap or cover all tokens).

Logging:
--------
Every _PRINT_INTERVAL seconds, logs the selected token ranges per batch item:
  [StreamingLLM] layer=N batch_size=B page_size=P key_top_count=K
    Batch 0: seq_len=512, critical=[0,16) (pages 0-0), recent=[384,512) (pages 24-31)
    Batch 1: seq_len=256, critical=[0,16) (pages 0-0), recent=[128,256) (pages 8-15)
"""

import logging
import os
import time

import torch

from vllm.attention.attention_dump_context import get_current_context

from .plain_decode_attention import _plain_decode_grouped_att_m_fwd
from .sparse_config import SparseConfig, get_shared_config_loader

logger = logging.getLogger(__name__)

# Global variable for print frequency control
_last_print_time = 0.0
_PRINT_INTERVAL = 10.0  # Print every 10 seconds

CONFIG_PATH = os.getenv("SPARSE_CONFIG_PATH", ".local/sparse_config.json")
# Created lazily on first decode so importing this module starts no watcher.
_config_loader = None
_sparse_config = None


def _create_streaming_llm_mask(
    b_seq_len: torch.Tensor,
    key_top_count: int,
    page_size: int,
    num_heads: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Create streaming LLM attention mask using vectorized GPU operations.

    Attends to:
    - Critical region: [0, page_size) — first page, always kept
    - Recent window: [max(page_size, seq_len - key_top_count), seq_len)

    Args:
        b_seq_len: Sequence lengths per batch item [batch]
        key_top_count: Number of recent tokens to keep in sliding window
        page_size: Size of one page (determines critical region size)
        num_heads: Number of query heads (mask is identical across all heads)
        device: Target device for tensor creation

    Returns:
        sparse_mask: [batch, num_heads, max_seq_len] bool tensor
                     True = keep, False = mask out
    """
    batch = b_seq_len.shape[0]
    max_seq_len = int(b_seq_len.max().item())
    q_num_heads = num_heads

    # Token position indices [1, max_seq_len]
    token_idx = torch.arange(max_seq_len, device=device).unsqueeze(0)
    # Sequence lengths [batch, 1]
    seq_lens = b_seq_len.unsqueeze(1)

    # Valid tokens mask: token is within the sequence
    valid_mask = token_idx < seq_lens  # [batch, max_seq_len]

    # Critical region: tokens [0, page_size)
    critical_mask = token_idx < page_size  # broadcasts to [batch, max_seq_len]

    # Recent window: tokens [window_start, seq_len)
    # window_start = max(page_size, seq_len - key_top_count)
    # clamp to page_size so critical and window don't double-count when window_start < page_size
    window_start = (seq_lens - key_top_count).clamp(min=page_size)  # [batch, 1]
    recent_mask = token_idx >= window_start  # [batch, max_seq_len]

    # Combined: keep if (critical OR recent) AND within valid range
    sparse_mask = (critical_mask | recent_mask) & valid_mask  # [batch, max_seq_len]

    # Expand to [batch, num_heads, max_seq_len] — all heads use the same mask
    num_heads = q_num_heads
    return sparse_mask.unsqueeze(1).expand(batch, num_heads, max_seq_len)


def _log_streaming_llm_selection(
    b_seq_len: torch.Tensor,
    key_top_count: int,
    page_size: int,
    layer_idx: int,
) -> None:
    """
    Log selected token ranges for the current batch in human-readable format.

    Uses start/end range notation since both critical and recent regions are contiguous.
    """
    batch = b_seq_len.shape[0]
    seq_lens = b_seq_len.tolist()

    lines = [
        f"[StreamingLLM] layer={layer_idx} batch_size={batch} "
        f"page_size={page_size} key_top_count={key_top_count}"
    ]

    for i, seq_len in enumerate(seq_lens):
        # Critical region: [0, page_size)
        critical_start = 0
        critical_end = min(page_size, seq_len)
        critical_page_start = 0
        critical_page_end = max(0, (critical_end - 1) // page_size)

        # Recent window: [window_start, seq_len)
        window_start = max(page_size, seq_len - key_top_count)
        recent_start = window_start
        recent_end = seq_len
        recent_page_start = window_start // page_size
        recent_page_end = max(0, (seq_len - 1) // page_size)

        # Check if everything is covered (no middle gap)
        if window_start <= page_size:
            lines.append(
                f"  Batch {i}: seq_len={seq_len}, "
                f"full coverage (seq_len <= page_size + key_top_count), "
                f"all pages=[0,{recent_page_end}]"
            )
        else:
            lines.append(
                f"  Batch {i}: seq_len={seq_len}, "
                f"critical=[{critical_start},{critical_end}) (pages {critical_page_start}-{critical_page_end}), "
                f"recent=[{recent_start},{recent_end}) (pages {recent_page_start}-{recent_page_end}), "
                f"masked=[{critical_end},{recent_start}) "
                f"(pages {critical_page_end + 1}-{recent_page_start - 1})"
            )

    logger.info("\n".join(lines))


def streaming_llm_decode_attention_fwd_grouped(
    q,
    k_buffer,
    v_buffer,
    o,
    lse,
    req_to_token,
    b_seq_len,
    attn_logits,
    num_kv_splits,
    sm_scale,
    page_size,
    logit_cap=0.0,
):
    """
    Streaming LLM Grouped Query Attention forward pass.

    Attends only to critical tokens (first page) and recent tokens (last key_top_count tokens).
    No QK computation is needed for mask generation — mask is purely position-based.

    Args:
        q: Query tensor [batch, num_heads, head_dim]
        k_buffer: Key cache buffer [num_blocks, page_size, num_kv_heads, head_dim]
        v_buffer: Value cache buffer [num_blocks, page_size, num_kv_heads, head_dim]
        o: Output tensor [batch, num_heads, head_dim]
        lse: Log-sum-exp tensor [batch, num_heads] (unused)
        req_to_token: Token mapping for paged attention [batch, max_blocks_per_seq]
        b_seq_len: Sequence lengths per batch [batch]
        attn_logits: Attention logits buffer (unused)
        num_kv_splits: Number of KV splits (unused)
        sm_scale: Attention scaling factor (1/sqrt(head_dim))
        page_size: Page size for paged attention
        logit_cap: Logit capping value (0 to disable)
    """
    global _sparse_config, _config_loader

    if _config_loader is None:
        _config_loader = get_shared_config_loader(CONFIG_PATH)
    _sparse_config = _config_loader.get_config()

    attn_context = get_current_context()
    if attn_context is None:
        raise RuntimeError(
            "TileSparse (TILESPARSE_MLA) requires a per-layer attention context, "
            "which is only injected by DeepSeek V2/V3 (via attention_dump_context "
            "in deepseek_v2.py). This backend currently supports those models "
            "only; other MLA models will not provide the layer index it needs."
        )
    layer_idx = attn_context.layer_idx

    key_top_count = _sparse_config.key_top_count

    # If key_top_count is None or this is one of the first two layers,
    # skip sparsification and fall back to plain attention
    if key_top_count is None or layer_idx < 2:
        _plain_decode_grouped_att_m_fwd(
            q,
            k_buffer,
            v_buffer,
            o,
            req_to_token,
            b_seq_len,
            sm_scale,
            page_size,
            logit_cap,
        )
        return

    # Check if periodic logging should happen
    global _last_print_time
    current_time = time.time()
    should_print = (current_time - _last_print_time) >= _PRINT_INTERVAL

    # Create streaming LLM mask (position-based, no QK computation needed)
    num_heads = q.shape[1]
    sparse_mask = _create_streaming_llm_mask(
        b_seq_len,
        key_top_count,
        page_size,
        num_heads,
        q.device,
    )

    # Periodic logging: log selected ranges in start/end format
    if should_print:
        _log_streaming_llm_selection(b_seq_len, key_top_count, page_size, layer_idx)
        _last_print_time = current_time

    # Run plain attention with the streaming LLM sparse mask
    _plain_decode_grouped_att_m_fwd(
        q,
        k_buffer,
        v_buffer,
        o,
        req_to_token,
        b_seq_len,
        sm_scale,
        page_size,
        logit_cap,
        sparse_mask,
    )
