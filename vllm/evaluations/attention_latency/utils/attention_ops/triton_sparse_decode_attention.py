# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Sparse Flash Attention Implementation for Decode Stage

Scope — performance path. This is the latency-oriented counterpart to the
accuracy prototype in vllm/attention/ops/tilesparse/tilesparse_decode_attention.py.
It applies the same TileSparse page/head selection but with a fused Flash-style
kernel (no materialized score matrix) and cached key digests, and relies on the
CUDA page-list construction in triton_sparse_impl/cuda_ext/create_page_lists.cu.
The two paths select identical pages/heads for a given budget; use this one for
latency measurements and the accuracy prototype for correctness checks.

This module provides a sparse version of Flash Attention that:
1. Uses the fused online softmax algorithm (not plain QK-softmax-V)
2. Accepts a sparse mask to skip computation for masked tokens
3. Reuses digest computation and mask creation from tilesparse_decode_attention

Key differences from dense Flash Attention:
- Accepts a `sparse_mask` parameter [batch, num_heads, max_seq_len] (bool)
- Loads mask values in the kernel and applies them to QK scores
- Only processes tokens where mask is True, skipping masked tokens

Key differences from plain sparse attention:
- Uses fused online softmax (Flash Attention style)
- Does not store intermediate QK scores or attention weights
- More memory efficient but harder to debug
"""

import logging
import torch
import triton
import triton.language as tl

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

is_hip_ = current_platform.is_rocm()

logger = logging.getLogger(__name__)

import torch.cuda.nvtx as nvtx

from .triton_sparse_impl.pre_attn import (
    compute_page_digest_kernel,
    estimate_page_scores_torch,
)

# The Select stage (page-list construction) MUST use the fused CUDA extension
# in the performance benchmark — there is deliberately no fallback. The old
# torch.compile version (pre_attn.create_page_lists_gpu) was the conference-
# submission implementation; the camera-ready results use this CUDA kernel, so
# a silent fallback would measure the wrong thing. The torch.compile version is
# kept only as the reference oracle for cuda_ext/test_correctness.py.
from .triton_sparse_impl.cuda_ext import create_page_lists_gpu

from .triton_sparse_impl.core_attn import (
    sparse_decode_grouped_att_m_fwd,
    decode_softmax_reducev_fwd,
)


def triton_sparse_decode_attention_fwd_grouped(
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
    key_top_count=None,
    critical_top_count=None,
    ambient_head_count=None,
    max_seq_len=None,
):
    """
    Sparse Flash Attention forward pass with page-based sparsification.

    This function implements sparse attention using Flash Attention algorithm:
    1. Computes page digest and importance scores (if sparsification enabled)
    2. Creates sparse mask on GPU (if sparsification enabled)
    3. Runs Flash Attention stage 1 with sparse mask
    4. Runs Flash Attention stage 2 to combine KV split results

    Args:
        q: Query tensor [batch, num_heads, head_dim]
        k_buffer: Key cache buffer [num_blocks, page_size, num_kv_heads, head_dim]
        v_buffer: Value cache buffer [num_blocks, page_size, num_kv_heads, head_dim]
        o: Output tensor [batch, num_heads, head_dim]
        lse: Log-sum-exp tensor [batch, num_heads]
        req_to_token: Token mapping for paged attention [batch, max_blocks_per_seq]
        b_seq_len: Sequence lengths per batch [batch]
        attn_logits: Attention logits buffer [batch, num_heads, num_kv_splits, head_dim + 1]
        num_kv_splits: Number of KV splits for parallel processing
        sm_scale: Attention scaling factor (1/sqrt(head_dim))
        page_size: Page size for paged attention
        logit_cap: Logit capping value (0 to disable)
        key_top_count: Number of key tokens to keep (None = keep all)
        critical_top_count: Number of critical tokens (None = all tokens are critical)
        ambient_head_count: Number of Q heads to use (None = use all heads)
        max_seq_len: Maximum sequence length (pre-computed to avoid CUDA sync)
    """
    with nvtx.range("triton_sparse_decode_attention_fwd_grouped", color="green"):
        # Check if sparsification is needed
        if key_top_count is None and ambient_head_count is None:
            # No sparsification needed, run dense Flash Attention
            with nvtx.range("dense_flash_attention", color="blue"):
                sparse_decode_grouped_att_m_fwd(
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
                    page_lists=None,  # No page lists
                    page_counts=None,
                )
        else:
            # Compute sparse mask
            batch, head_num = q.shape[0], q.shape[1]
            Lk = k_buffer.shape[-1]

            # Use pre-computed max_seq_len to avoid CUDA sync
            if max_seq_len is None:
                # Fallback: compute from b_seq_len (causes CUDA sync)
                max_seq_len = int(torch.max(b_seq_len).item())

            max_num_pages = (max_seq_len + page_size - 1) // page_size

            # Determine block sizes
            if Lk == 576:
                BLOCK_DMODEL = 512
                BLOCK_DPE = 64
            elif Lk == 288:
                BLOCK_DMODEL = 256
                BLOCK_DPE = 32
            else:
                BLOCK_DMODEL = triton.next_power_of_2(Lk)
                BLOCK_DPE = 0

            # Allocate tensors for page digest
            # Use same dtype as Q to avoid type conversion overhead later
            page_mins = torch.zeros(
                (batch, max_num_pages, Lk),
                dtype=q.dtype,
                device=q.device,
            )
            page_maxs = torch.zeros(
                (batch, max_num_pages, Lk),
                dtype=q.dtype,
                device=q.device,
            )

            # Compute page digest (min/max)
            with nvtx.range("compute_page_digest", color="yellow"):
                grid_digest = (batch, max_num_pages)
                compute_page_digest_kernel[grid_digest](
                    k_buffer,
                    page_mins,
                    page_maxs,
                    req_to_token,
                    b_seq_len,
                    req_to_token.stride(0),
                    k_buffer.stride(-3),
                    k_buffer.stride(-2),
                    page_mins.stride(0),
                    page_mins.stride(1),
                    page_maxs.stride(0),
                    page_maxs.stride(1),
                    BLOCK_DMODEL=BLOCK_DMODEL,
                    BLOCK_DPE=BLOCK_DPE,
                    PAGE_SIZE=page_size,
                    Lk=Lk,
                    USE_ROBUST_BOUNDS=True,
                    num_warps=4,
                    num_stages=2,
                )

            # Estimate page scores
            # Use PyTorch implementation with einsum
            with nvtx.range("estimate_page_scores", color="orange"):
                page_scores = estimate_page_scores_torch(
                    q,
                    page_mins,
                    page_maxs,
                    sm_scale,
                )
                page_scores = page_scores.clone()

            # Create page lists on GPU
            with nvtx.range("create_page_lists", color="purple"):
                actual_key_top_count = (
                    key_top_count if key_top_count is not None else int(max_seq_len)
                )
                actual_critical_top_count = (
                    critical_top_count if critical_top_count is not None else int(max_seq_len)
                )
                actual_ambient_head_count = (
                    ambient_head_count if ambient_head_count is not None else int(head_num)
                )

                page_lists, page_counts = create_page_lists_gpu(
                    page_scores,
                    b_seq_len,
                    actual_key_top_count,
                    actual_critical_top_count,
                    actual_ambient_head_count,
                    page_size,
                )

            # Run sparse Flash Attention stage 1 with page lists
            with nvtx.range("sparse_flash_attention_stage1", color="red"):
                sparse_decode_grouped_att_m_fwd(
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
                    page_lists=page_lists,
                    page_counts=page_counts,
                )

        # Run Flash Attention stage 2 (same for dense and sparse)
        with nvtx.range("flash_attention_stage2", color="cyan"):
            decode_softmax_reducev_fwd(
                attn_logits, q, o, lse, v_buffer, b_seq_len, num_kv_splits
            )
