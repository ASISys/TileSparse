# Plain = Non-Flash and None-Paged

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Plain Step-by-Step Attention Implementation for Educational Purposes

This module provides a plain version of attention computation that explicitly
separates the three main steps of the attention mechanism for educational and
debugging purposes:

1. QUERY-KEY DOT PRODUCT: Compute raw attention scores (Q·K^T)
   - Multiply query vectors with key vectors
   - Apply scaling factor (1/sqrt(d_k)) for numerical stability
   - Apply logit capping if specified
   - Store intermediate scores in memory

2. SOFTMAX NORMALIZATION: Convert scores to attention weights
   - Find maximum score for numerical stability
   - Compute exponentials and sum for normalization
   - Apply softmax to get probability distribution over sequence
   - Store normalized attention weights in memory

3. ATTENTION-VALUE MULTIPLICATION: Compute final output (Attention·V)
   - Multiply attention weights with value vectors
   - Accumulate weighted values to produce context-aware output
   - Store final attention output

Unlike Flash Attention which fuses these operations for memory efficiency,
this implementation stores intermediate results, making each step visible
and easier to understand. This is ideal for:
- Educational purposes to understand attention mechanics
- Debugging attention computations
- Experimenting with attention modifications
- Understanding MLA (Multi-head Latent Attention) architectures

Trade-offs:
+ Easier to understand and debug
+ Each step is explicit and modifiable
+ Excellent for studying MLA architectures
+ Clear visualization of grouped query attention patterns
- Higher memory usage (stores intermediate tensors)
- Potentially slower due to multiple kernel launches

MLA Architecture Benefits:
- Demonstrates how multiple query heads share single key-value head
- Shows memory efficiency of grouped query attention
- Makes the H_Q:H_KV ratio explicit and understandable
- Helps understand parameter sharing in modern architectures
"""

import logging
import torch
import triton
import triton.language as tl

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

is_hip_ = current_platform.is_rocm()

logger = logging.getLogger(__name__)


@triton.jit
def tanh(x):
    # Tanh is just a scaled sigmoid
    return 2 * tl.sigmoid(2 * x) - 1


@triton.jit
def _plain_qk_kernel(
    Q,
    K_Buffer,
    QK_Scores,
    sm_scale,
    Req_to_tokens,
    B_Seqlen,
    stride_req_to_tokens_b,
    stride_qbs,
    stride_qh,
    stride_buf_kbs,
    stride_buf_kh,
    stride_scores_b,
    stride_scores_h,
    stride_scores_s,
    kv_group_num: tl.constexpr,
    q_head_num: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DPE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    logit_cap: tl.constexpr,
    Lk: tl.constexpr,
):
    """
    STEP 1: Compute Query-Key dot products (Q·K^T)

    This kernel computes the raw attention scores by performing matrix multiplication
    between queries and keys. This is the first step in the attention mechanism:

    scores[i,j] = (Q[i] · K[j]) * scale

    Where:
    - Q[i] is the query vector for head i
    - K[j] is the key vector for position j in the sequence
    - scale is the normalization factor (1/sqrt(d_k))
    """
    cur_batch = tl.program_id(0)
    cur_head_id = tl.program_id(1)
    cur_kv_head = cur_head_id // tl.cdiv(kv_group_num, BLOCK_H)

    if kv_group_num > BLOCK_H:
        VALID_BLOCK_H: tl.constexpr = BLOCK_H
    else:
        VALID_BLOCK_H: tl.constexpr = kv_group_num
    cur_head = cur_head_id * VALID_BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < (cur_head_id + 1) * VALID_BLOCK_H
    mask_h = mask_h & (cur_head < q_head_num)

    offs_d = tl.arange(0, BLOCK_DMODEL)
    mask_d = offs_d < Lk
    cur_batch_seq_len = tl.load(B_Seqlen + cur_batch)
    cur_batch_req_idx = cur_batch

    # Load query vectors for current batch and heads
    offs_q = cur_batch * stride_qbs + cur_head[:, None] * stride_qh + offs_d[None, :]
    q = tl.load(Q + offs_q, mask=(mask_h[:, None]) & (mask_d[None, :]), other=0.0)

    # Handle positional encoding if present
    if BLOCK_DPE > 0:
        offs_dpe = BLOCK_DMODEL + tl.arange(0, BLOCK_DPE)
        mask_dpe = offs_dpe < Lk
        off_qpe = (
            cur_batch * stride_qbs + cur_head[:, None] * stride_qh + offs_dpe[None, :]
        )
        qpe = tl.load(
            Q + off_qpe, mask=(mask_h[:, None]) & (mask_dpe[None, :]), other=0.0
        )

    # Iterate through all key positions in the sequence
    for start_n in range(0, cur_batch_seq_len, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        # Get page numbers and locations for paged attention
        kv_page_number = tl.load(
            Req_to_tokens
            + stride_req_to_tokens_b * cur_batch_req_idx
            + offs_n // PAGE_SIZE,
            mask=offs_n < cur_batch_seq_len,
            other=0,
        )
        kv_loc = kv_page_number * PAGE_SIZE + offs_n % PAGE_SIZE

        # Load key vectors from buffer
        offs_buf_k = (
            kv_loc[None, :] * stride_buf_kbs
            + cur_kv_head * stride_buf_kh
            + offs_d[:, None]
        )
        k = tl.load(
            K_Buffer + offs_buf_k,
            mask=(offs_n[None, :] < cur_batch_seq_len) & (mask_d[:, None]),
            other=0.0,
        )

        # Compute Q·K^T dot product
        qk = tl.dot(q, k.to(q.dtype))

        # Add positional encoding contribution if present
        if BLOCK_DPE > 0:
            offs_buf_kpe = (
                kv_loc[None, :] * stride_buf_kbs
                + cur_kv_head * stride_buf_kh
                + offs_dpe[:, None]
            )
            kpe = tl.load(
                K_Buffer + offs_buf_kpe,
                mask=(offs_n[None, :] < cur_batch_seq_len) & (mask_dpe[:, None]),
                other=0.0,
            )
            qk += tl.dot(qpe, kpe.to(qpe.dtype))

        # Apply scaling factor (1/sqrt(d_k))
        qk *= sm_scale

        # Apply logit capping if specified
        if logit_cap > 0:
            qk = logit_cap * tanh(qk / logit_cap)

        # Mask out invalid positions and store scores
        qk = tl.where(
            mask_h[:, None] & (offs_n[None, :] < cur_batch_seq_len), qk, float("-inf")
        )

        # Store the computed Q·K^T scores
        offs_scores = (
            cur_batch * stride_scores_b
            + cur_head[:, None] * stride_scores_h
            + offs_n[None, :] * stride_scores_s
        )
        tl.store(
            QK_Scores + offs_scores,
            qk,
            mask=(mask_h[:, None]) & (offs_n[None, :] < cur_batch_seq_len),
        )


@triton.jit
def _plain_softmax_kernel(
    QK_Scores,
    Attention_Weights,
    B_Seqlen,
    stride_scores_b,
    stride_scores_h,
    stride_scores_s,
    stride_weights_b,
    stride_weights_h,
    stride_weights_s,
    q_head_num: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """
    STEP 2: Apply Softmax normalization to attention scores

    This kernel converts the raw Q·K^T scores into normalized attention weights
    using the softmax function. This is the second step in attention:

    weights[i,j] = exp(scores[i,j]) / sum_k(exp(scores[i,k]))

    The softmax ensures that attention weights sum to 1 across all sequence positions,
    creating a probability distribution over the input sequence.
    """
    cur_batch = tl.program_id(0)
    cur_head_id = tl.program_id(1)

    # head handling to avoid complex branching
    cur_head = cur_head_id
    mask_h = cur_head < q_head_num

    cur_batch_seq_len = tl.load(B_Seqlen + cur_batch)

    # Find maximum score for numerical stability (prevents overflow in exp)
    max_score = -float("inf")

    for start_n in range(0, cur_batch_seq_len, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        offs_scores = (
            cur_batch * stride_scores_b
            + cur_head * stride_scores_h
            + offs_n * stride_scores_s
        )

        # Load scores for this block
        scores = tl.load(
            QK_Scores + offs_scores,
            mask=(offs_n < cur_batch_seq_len) & mask_h,
            other=float("-inf"),
        )

        # Update running maximum
        block_max = tl.max(scores)
        max_score = tl.maximum(max_score, block_max)

    # Compute sum of exponentials for normalization
    exp_sum = 0.0

    for start_n in range(0, cur_batch_seq_len, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        offs_scores = (
            cur_batch * stride_scores_b
            + cur_head * stride_scores_h
            + offs_n * stride_scores_s
        )

        # Load scores and compute exp(score - max_score) for numerical stability
        scores = tl.load(
            QK_Scores + offs_scores,
            mask=(offs_n < cur_batch_seq_len) & mask_h,
            other=float("-inf"),
        )

        exp_scores = tl.exp(scores - max_score)
        exp_sum += tl.sum(exp_scores)

    # Compute and store normalized attention weights
    for start_n in range(0, cur_batch_seq_len, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        offs_scores = (
            cur_batch * stride_scores_b
            + cur_head * stride_scores_h
            + offs_n * stride_scores_s
        )
        offs_weights = (
            cur_batch * stride_weights_b
            + cur_head * stride_weights_h
            + offs_n * stride_weights_s
        )

        # Load scores and compute normalized weights
        scores = tl.load(
            QK_Scores + offs_scores,
            mask=(offs_n < cur_batch_seq_len) & mask_h,
            other=float("-inf"),
        )

        # Apply softmax: exp(score - max) / sum_exp
        weights = tl.exp(scores - max_score) / exp_sum

        # Store normalized attention weights
        tl.store(
            Attention_Weights + offs_weights,
            weights,
            mask=(offs_n < cur_batch_seq_len) & mask_h,
        )


@triton.jit
def _plain_attn_value_kernel(
    Attention_Weights,
    V_Buffer,
    Output,
    Req_to_tokens,
    B_Seqlen,
    stride_weights_b,
    stride_weights_h,
    stride_weights_s,
    stride_req_to_tokens_b,
    stride_buf_vbs,
    stride_buf_vh,
    stride_out_b,
    stride_out_h,
    kv_group_num: tl.constexpr,
    q_head_num: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    Lv: tl.constexpr,
):
    """
    STEP 3: Multiply attention weights by values (Attention·V)

    This kernel performs the final step of attention computation by multiplying
    the normalized attention weights with the value vectors:

    output[i] = sum_j(weights[i,j] * V[j])

    Where:
    - weights[i,j] is the attention weight from query i to key/value j
    - V[j] is the value vector at position j
    - output[i] is the final attention output for query i

    This weighted sum produces the context-aware representation for each query.
    """
    cur_batch = tl.program_id(0)
    cur_head_id = tl.program_id(1)
    cur_kv_head = cur_head_id // tl.cdiv(kv_group_num, BLOCK_H)

    if kv_group_num > BLOCK_H:
        VALID_BLOCK_H: tl.constexpr = BLOCK_H
    else:
        VALID_BLOCK_H: tl.constexpr = kv_group_num
    cur_head = cur_head_id * VALID_BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < (cur_head_id + 1) * VALID_BLOCK_H
    mask_h = mask_h & (cur_head < q_head_num)

    offs_dv = tl.arange(0, BLOCK_DV)
    mask_dv = offs_dv < Lv
    cur_batch_seq_len = tl.load(B_Seqlen + cur_batch)
    cur_batch_req_idx = cur_batch

    # Initialize output accumulator
    acc = tl.zeros([BLOCK_H, BLOCK_DV], dtype=tl.float32)

    # Iterate through all value positions in the sequence
    for start_n in range(0, cur_batch_seq_len, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        # Get page numbers and locations for paged attention
        kv_page_number = tl.load(
            Req_to_tokens
            + stride_req_to_tokens_b * cur_batch_req_idx
            + offs_n // PAGE_SIZE,
            mask=offs_n < cur_batch_seq_len,
            other=0,
        )
        kv_loc = kv_page_number * PAGE_SIZE + offs_n % PAGE_SIZE

        # Load attention weights for this block
        offs_weights = (
            cur_batch * stride_weights_b
            + cur_head[:, None] * stride_weights_h
            + offs_n[None, :] * stride_weights_s
        )
        weights = tl.load(
            Attention_Weights + offs_weights,
            mask=(mask_h[:, None]) & (offs_n[None, :] < cur_batch_seq_len),
            other=0.0,
        )

        # Load value vectors from buffer
        offs_buf_v = (
            kv_loc[:, None] * stride_buf_vbs
            + cur_kv_head * stride_buf_vh
            + offs_dv[None, :]
        )
        v = tl.load(
            V_Buffer + offs_buf_v,
            mask=(offs_n[:, None] < cur_batch_seq_len) & (mask_dv[None, :]),
            other=0.0,
        )

        # Accumulate weighted values: output += weights * values
        acc += tl.dot(weights.to(v.dtype), v)

    # Store final attention output
    offs_out = (
        cur_batch * stride_out_b + cur_head[:, None] * stride_out_h + offs_dv[None, :]
    )
    tl.store(
        Output + offs_out,
        acc,
        mask=(mask_h[:, None]) & (mask_dv[None, :]),
    )


def _plain_decode_grouped_att_m_fwd(
    q,
    k_buffer,
    v_buffer,
    o,
    Req_to_tokens,
    B_Seqlen,
    sm_scale,
    page_size,
    logit_cap,
    sparse_mask=None,
):
    """
    plain step-by-step attention computation for educational purposes.

    This function implements attention in three explicit, separate steps:
    1. Compute Q·K^T attention scores
    2. Apply softmax normalization to get attention weights
    3. Multiply attention weights by values to get final output

    Unlike the optimized Flash Attention implementation, this version stores
    intermediate results (scores and weights) in memory, making each step
    of the attention computation visible and understandable.

    Args:
        q: Query tensor [batch, num_heads, head_dim]
        k_buffer: Key cache buffer [..., num_kv_heads, head_dim]
        v_buffer: Value cache buffer [..., num_kv_heads, head_dim]
        o: Output tensor [batch, num_heads, head_dim]
        Req_to_tokens: Token mapping for paged attention
        B_Seqlen: Sequence lengths per batch
        sm_scale: Attention scaling factor (1/sqrt(head_dim))
        page_size: Page size for paged attention
        logit_cap: Logit capping value (0 to disable)
        sparse_mask: Optional sparse mask [batch, num_heads, max_seq_len] (True=keep, False=drop)
    """
    BLOCK = 32
    Lk = k_buffer.shape[-1]
    Lv = v_buffer.shape[-1]

    # [TODO] work around shmem limit on MI3xx
    if is_hip_ and Lk >= 576:
        BLOCK = 16

    if Lk == 576:
        BLOCK_DMODEL = 512
        BLOCK_DPE = 64
    elif Lk == 288:
        BLOCK_DMODEL = 256
        BLOCK_DPE = 32
    else:
        BLOCK_DMODEL = triton.next_power_of_2(Lk)
        BLOCK_DPE = 0
    BLOCK_DV = triton.next_power_of_2(Lv)

    batch, head_num = q.shape[0], q.shape[1]
    kv_group_num = q.shape[1] // k_buffer.shape[-2]
    max_seq_len = torch.max(B_Seqlen).item()

    BLOCK_H = 16
    grid_qk = (
        batch,
        triton.cdiv(head_num, min(BLOCK_H, kv_group_num)),
    )
    grid_softmax = (
        batch,
        head_num,  # Process one head at a time for simplicity
    )
    grid_attn_val = (
        batch,
        triton.cdiv(head_num, min(BLOCK_H, kv_group_num)),
    )

    # Allocate intermediate tensors for storing attention scores and weights
    # Shape: [batch, num_heads, max_seq_len]
    qk_scores = torch.empty(
        (batch, head_num, max_seq_len),
        dtype=torch.float32,
        device=q.device,
    )
    attention_weights = torch.empty(
        (batch, head_num, max_seq_len),
        dtype=torch.float32,
        device=q.device,
    )

    extra_kargs = {}
    num_stages = 2
    if is_hip_:
        extra_kargs = {"waves_per_eu": 1, "matrix_instr_nonkdim": 16, "kpack": 2}
        num_stages = 1

    # STEP 1: Compute Q·K^T attention scores
    _plain_qk_kernel[grid_qk](
        q,
        k_buffer,
        qk_scores,
        sm_scale,
        Req_to_tokens,
        B_Seqlen,
        Req_to_tokens.stride(0),
        q.stride(0),
        q.stride(1),
        k_buffer.stride(-3),
        k_buffer.stride(-2),
        qk_scores.stride(0),
        qk_scores.stride(1),
        qk_scores.stride(2),
        kv_group_num=kv_group_num,
        q_head_num=head_num,
        BLOCK_DMODEL=BLOCK_DMODEL,
        BLOCK_DPE=BLOCK_DPE,
        BLOCK_N=BLOCK,
        BLOCK_H=BLOCK_H,
        PAGE_SIZE=page_size,
        logit_cap=logit_cap,
        Lk=Lk,
        num_warps=4,
        num_stages=num_stages,
        **extra_kargs,
    )

    if sparse_mask is not None:
        # Ensure sparse_mask is boolean type (True=Keep, False=Drop)
        if sparse_mask.dtype != torch.bool:
            sparse_mask = sparse_mask.bool()

        # We want to mask out positions where sparse_mask is False, so mask_indices = ~sparse_mask
        mask_indices = ~sparse_mask

        # Check shape consistency
        assert (
            mask_indices.shape == qk_scores.shape
        ), f"sparse_mask shape {mask_indices.shape} does not match qk_scores shape {qk_scores.shape}"

        # Apply mask: set positions to -inf where mask_indices is True (original sparse_mask is False)
        qk_scores.masked_fill_(mask_indices, float("-inf"))

    # STEP 2: Apply softmax normalization to get attention weights
    _plain_softmax_kernel[grid_softmax](
        qk_scores,
        attention_weights,
        B_Seqlen,
        qk_scores.stride(0),
        qk_scores.stride(1),
        qk_scores.stride(2),
        attention_weights.stride(0),
        attention_weights.stride(1),
        attention_weights.stride(2),
        q_head_num=head_num,
        BLOCK_N=BLOCK,
        BLOCK_H=1,  # Process one head at a time
        num_warps=4,
        num_stages=num_stages,
        **extra_kargs,
    )

    # STEP 3: Multiply attention weights by values to get final output
    _plain_attn_value_kernel[grid_attn_val](
        attention_weights,
        v_buffer,
        o,
        Req_to_tokens,
        B_Seqlen,
        attention_weights.stride(0),
        attention_weights.stride(1),
        attention_weights.stride(2),
        Req_to_tokens.stride(0),
        v_buffer.stride(-3),
        v_buffer.stride(-2),
        o.stride(0),
        o.stride(1),
        kv_group_num=kv_group_num,
        q_head_num=head_num,
        BLOCK_DV=BLOCK_DV,
        BLOCK_N=BLOCK,
        BLOCK_H=BLOCK_H,
        PAGE_SIZE=page_size,
        Lv=Lv,
        num_warps=4,
        num_stages=num_stages,
        **extra_kargs,
    )


def plain_decode_attention_fwd_grouped(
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
    Plain Grouped Query Attention forward pass for educational purposes.

    This function provides a step-by-step implementation of attention computation
    that explicitly separates the three main operations:
    1. Query-Key dot product computation
    2. Softmax normalization
    3. Attention-Value multiplication

    This implementation is designed for:
    - Educational purposes to understand attention mechanics
    - Debugging attention computations
    - Experimenting with attention modifications
    - Understanding MLA (Multi-head Latent Attention) architectures

    The function maintains the same interface as the optimized version but
    uses higher memory to store intermediate results, making each step visible.

    Args:
        q: Query tensor [batch, num_heads, head_dim]
        k_buffer: Key cache buffer [..., num_kv_heads, head_dim]
        v_buffer: Value cache buffer [..., num_kv_heads, head_dim]
        o: Output tensor [batch, num_heads, head_dim]
        lse: Log-sum-exp tensor [batch, num_heads] (unused in plain version)
        req_to_token: Token mapping for paged attention
        b_seq_len: Sequence lengths per batch
        attn_logits: Attention logits buffer (unused in plain version)
        num_kv_splits: Number of KV splits (unused in plain version)
        sm_scale: Attention scaling factor (1/sqrt(head_dim))
        page_size: Page size for paged attention
        logit_cap: Logit capping value (0 to disable)

    Note:
        The lse, attn_logits and num_kv_splits parameters are kept for interface
        compatibility but are not used in the plain implementation.
    """
    # Use plain step-by-step implementation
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
