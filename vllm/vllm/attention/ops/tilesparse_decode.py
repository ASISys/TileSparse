# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
TileSparse decode-attention dispatcher.

This module is a thin router. It selects a decode-attention kernel based on the
TILESPARSE_MODE environment variable and otherwise delegates to vLLM's upstream
fused Triton decode kernels, which are *imported* here rather than copied. Only
the TileSparse-specific dispatch lives in this file; the fused full-attention
kernels are unchanged upstream code in
``vllm.attention.ops.triton_decode_attention``.
"""

import logging
import os

from vllm.attention.ops.triton_decode_attention import (
    _decode_grouped_att_m_fwd,
    _decode_softmax_reducev_fwd,
    decode_attention_fwd_normal,
)

from .tilesparse.plain_decode_attention import (
    plain_decode_attention_fwd_grouped,
)
from .tilesparse.tilesparse_decode_attention import (
    tilesparse_decode_attention_fwd_grouped,
)
from .tilesparse.torch_decode_attention import (
    decode_attention_fwd_grouped_simplified_pytorch,
)
from .tilesparse.streaming_llm_decode_attention import (
    streaming_llm_decode_attention_fwd_grouped,
)

logger = logging.getLogger(__name__)

# TileSparse decode-attention mode selector. A single env var replaces the old
# family of USE_*_ATTENTION booleans; each value routes
# decode_attention_fwd_grouped to a different decode kernel:
#   "full"       fused Flash-decode over all pages/heads (default; Full Attention)
#   "tilesparse" QK 2D sparse decode — the paper's main method
#   "streaming"  StreamingLLM position-based sparsity (baseline)
#   "torch"      pure-PyTorch reference (slow; correctness checks)
#   "plain"      non-fused step-by-step attention (required for ATTENTION_DUMP)
_TILESPARSE_MODES = ("full", "tilesparse", "streaming", "torch", "plain")

TILESPARSE_MODE = os.environ.get("TILESPARSE_MODE", "full").lower()
if TILESPARSE_MODE not in _TILESPARSE_MODES:
    logger.warning(
        "Unknown TILESPARSE_MODE=%r; falling back to 'full'. Valid modes: %s",
        TILESPARSE_MODE,
        ", ".join(_TILESPARSE_MODES),
    )
    TILESPARSE_MODE = "full"

if os.environ.get("ATTENTION_DUMP", "0") == "1":
    # Only the plain (non-fused) path materializes the full score tensor that
    # ATTENTION_DUMP records, so force it regardless of the requested mode.
    logger.warning("ATTENTION_DUMP enabled - forcing TILESPARSE_MODE='plain'")
    TILESPARSE_MODE = "plain"


def set_plain_attention_mode(enabled: bool):
    """Toggle the plain (non-fused) decode path at runtime.

    Kept for the plain-attention unit tests; flips TILESPARSE_MODE between
    'plain' and 'full'.
    """
    global TILESPARSE_MODE
    TILESPARSE_MODE = "plain" if enabled else "full"


def decode_attention_fwd_grouped(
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
    Grouped Query Attention forward pass, dispatched by TILESPARSE_MODE.

    The active kernel is selected by TILESPARSE_MODE (see top of module):
    "full" (default fused Flash-decode), "tilesparse", "streaming", "torch",
    or "plain" (non-fused step-by-step; also forced by ATTENTION_DUMP). All
    modes produce the same output shape; only "full" uses the upstream fused
    kernels, the others route to the TileSparse implementations.
    """
    if TILESPARSE_MODE == "streaming":
        streaming_llm_decode_attention_fwd_grouped(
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
            logit_cap,
        )
    elif TILESPARSE_MODE == "tilesparse":
        tilesparse_decode_attention_fwd_grouped(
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
            logit_cap,
        )
    elif TILESPARSE_MODE == "torch":
        decode_attention_fwd_grouped_simplified_pytorch(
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
            logit_cap,
        )
    elif TILESPARSE_MODE == "plain":
        # Use plain step-by-step implementation for educational purposes
        plain_decode_attention_fwd_grouped(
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
            logit_cap,
        )
    else:
        # Use optimized Flash Attention implementation (default): upstream fused
        # Triton decode kernels.
        _decode_grouped_att_m_fwd(
            q,
            k_buffer,
            v_buffer,
            attn_logits,
            req_to_token,
            b_seq_len,
            num_kv_splits,
            sm_scale,
            page_size,
            logit_cap,
        )
        _decode_softmax_reducev_fwd(
            attn_logits, q, o, lse, v_buffer, b_seq_len, num_kv_splits
        )


def decode_attention_fwd(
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
    page_size=1,
    logit_cap=0.0,
):
    assert num_kv_splits == attn_logits.shape[2]
    kv_group_num = q.shape[1] // v_buffer.shape[-2]

    if kv_group_num == 1:
        # MHA — upstream non-grouped path (no TileSparse sparsity applies).
        decode_attention_fwd_normal(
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
            logit_cap,
        )
    else:
        # GQA/MQA/MLA
        decode_attention_fwd_grouped(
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
            logit_cap,
        )
