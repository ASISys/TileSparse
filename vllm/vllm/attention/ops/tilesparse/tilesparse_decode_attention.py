# "Plain" = non-fused, step-by-step attention: separate QK / softmax / AV
# Triton kernels (materializes the full score matrix), as opposed to a fused
# FlashAttention kernel. It still operates on the paged KV cache.

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Sparse Plain Step-by-Step Attention Implementation

Scope — accuracy prototype only. This module exists to measure the *accuracy*
of the TileSparse page/head selection policy under a given theoretical sparsity
budget (key_top_count / critical_top_count / ambient_head_count); it is not the
implementation used for latency numbers. Two deliberate simplifications set it
apart from the production kernel:
  - it is written in torch/Triton with an explicit, materialized score matrix
    (the step-by-step form below) rather than the optimized CUDA path, and
  - it recomputes each page's key digest (min/max) every decode step instead of
    caching it. Caching the digest only affects speed, not which pages/heads are
    selected, so it is omitted here to keep the reference simple.
For the performance implementation used in the latency experiments — the fused
Flash-style kernel plus CUDA page-list construction — see
evaluations/attention_latency/utils/attention_ops/triton_sparse_impl/
(CUDA kernel in cuda_ext/create_page_lists.cu).

This module provides a sparse version of plain attention computation that explicitly
separates the attention mechanism into steps with sparsification:

0. SPARSE MASK COMPUTATION: Compute sparse mask based on Q and K (before QK computation)
   - Compute page digest (min/max) for K cache using Triton kernels
   - Estimate page importance scores using Triton kernels
   - Select top pages and heads based on budget using GPU-vectorized operations
   - Create sparse mask [batch, num_heads, max_seq_len] with 0 for selected, -inf for masked

1. QUERY-KEY DOT PRODUCT: Compute raw attention scores (Q·K^T)
   - Multiply query vectors with key vectors
   - Apply scaling factor (1/sqrt(d_k)) for numerical stability
   - Apply logit capping if specified
   - Store intermediate scores in memory

2. APPLY SPARSE MASK: Apply sparsification mask to QK scores
   - Add sparse mask to QK scores (0 for selected, -inf for masked)
   - Masked positions become -inf and will be 0 after softmax

3. SOFTMAX NORMALIZATION: Convert scores to attention weights
   - Find maximum score for numerical stability
   - Compute exponentials and sum for normalization
   - Apply softmax to get probability distribution over sequence
   - Masked positions become 0 after softmax

4. ATTENTION-VALUE MULTIPLICATION: Compute final output (Attention·V)
   - Multiply attention weights with value vectors
   - Accumulate weighted values to produce context-aware output
   - Store final attention output

Sparse Attention Strategy:
--------------------------
- Page-based sparsification with configurable page size
- Min/Max digest for efficient page-query correlation estimation
- Parameterized sparsification using absolute counts (key_top_count, critical_top_count, ambient_head_count)
  - key_top_count: Number of key tokens to keep (converted to pages internally, None = keep all)
  - critical_top_count: Number of critical tokens that use all Q heads (converted to pages internally, None = all pages are critical)
                    NOTE: This includes special pages (last, second-to-last)
  - ambient_head_count: Number of Q heads to use for computation (None = use all heads)
- Special handling for last two pages: they are always selected as critical
  (following Quest and ArkVale, which likewise always keep the most recent pages)
- Critical pages use all Q heads, non-critical pages use selected Q heads

GPU Optimization:
-----------------
The sparse mask creation is fully GPU-accelerated using vectorized operations:
- argsort + rank-based masking for variable-length top-k (no batch loops)
- Boolean masks for special pages handling
- repeat_interleave for page-to-token mapping
- All operations stay on GPU, no CPU synchronization

This eliminates the batch loop bottleneck and enables efficient processing
of variable-length sequences in a single batch.

Trade-offs:
+ Easier to understand and debug than fused implementations
+ Each step is explicit and modifiable
+ Excellent for studying sparse attention patterns
+ GPU-accelerated mask creation with no batch loops
+ Clear visualization of sparsification decisions
- Higher memory usage (stores intermediate tensors)
- Potentially slower than fused kernels for dense attention
+ Much faster than CPU-based mask creation for sparse attention
"""

import logging
import os
import time
from typing import Optional

USE_ROBUST_BOUNDS: bool = os.environ.get("USE_ROBUST_BOUNDS", "1") != "0"
import triton
import triton.language as tl
import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

from .plain_decode_attention import (
    _plain_qk_kernel,
    _plain_softmax_kernel,
    _plain_attn_value_kernel,
    _plain_decode_grouped_att_m_fwd,
)

from vllm.attention.attention_dump_context import (
    get_current_context,
)

from .sparse_config import SparseConfig, get_shared_config_loader
from .dynamic_sparse_manager import LayerManagerRegistry, SparseCandidate
from .autotuner import (
    generate_candidates,
    evaluate_candidates,
    compute_estimated_importance,
    IMPORTANCE_METHOD,
)

is_hip_ = current_platform.is_rocm()

logger = logging.getLogger(__name__)

# Development-only timing instrumentation, off by default (see TILESPARSE_TIMING).
_ENABLE_TIMING = os.environ.get("TILESPARSE_TIMING", "0") != "0"
_last_print_time = 0.0
_PRINT_INTERVAL = 10.0  # Print timing at most once every 10 seconds


CONFIG_PATH = os.getenv("SPARSE_CONFIG_PATH", ".local/sparse_config.json")
# The config loader is created lazily on first decode (see below) so that merely
# importing this module does not start a filesystem watcher thread.
config_loader = None
sparse_config: Optional[SparseConfig] = None


@triton.jit
def _compute_page_digest_kernel(
    K_Buffer,
    Page_Mins,
    Page_Maxs,
    Req_to_tokens,
    B_Seqlen,
    stride_req_to_tokens_b,
    stride_buf_kbs,
    stride_buf_kh,
    stride_mins_b,
    stride_mins_p,
    stride_maxs_b,
    stride_maxs_p,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DPE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    Lk: tl.constexpr,
    USE_ROBUST_BOUNDS: tl.constexpr,  # whether to use the robust-bounds strategy
):
    """
    Compute min/max digest for each page of K cache.

    Supports PE (Position Encoding):
    - K_Buffer layout: [main_part (BLOCK_DMODEL), pe_part (BLOCK_DPE)]
    - Computes the min/max digest of both main_part and pe_part

    When USE_ROBUST_BOUNDS=True:
        Robust strategy: derive the bounds from the center and mean distance to
        reduce the influence of outliers.
    When USE_ROBUST_BOUNDS=False:
        Use the raw min/max values directly.

    Grid: (batch, max_num_pages)
    Each program computes digest for one page of one request.
    """
    cur_batch = tl.program_id(0)
    cur_page = tl.program_id(1)

    cur_batch_seq_len = tl.load(B_Seqlen + cur_batch)
    cur_batch_req_idx = cur_batch

    # Calculate number of pages for this request
    num_pages = (cur_batch_seq_len + PAGE_SIZE - 1) // PAGE_SIZE

    # Skip if this page doesn't exist for this request
    if cur_page >= num_pages:
        return

    # Calculate token range for this page
    page_start_token = cur_page * PAGE_SIZE
    page_end_token = tl.minimum(page_start_token + PAGE_SIZE, cur_batch_seq_len)
    page_num_tokens = page_end_token - page_start_token

    if page_num_tokens <= 0:
        return

    # Initialize accumulators for min/max (main part)
    offs_d = tl.arange(0, BLOCK_DMODEL)
    mask_d = offs_d < Lk

    # Initialize with extreme values
    raw_mins = tl.full([BLOCK_DMODEL], float("inf"), dtype=tl.float32)
    raw_maxs = tl.full([BLOCK_DMODEL], float("-inf"), dtype=tl.float32)

    # PE part initialization (if present)
    if BLOCK_DPE > 0:
        offs_dpe = BLOCK_DMODEL + tl.arange(0, BLOCK_DPE)
        mask_dpe = offs_dpe < Lk
        raw_mins_pe = tl.full([BLOCK_DPE], float("inf"), dtype=tl.float32)
        raw_maxs_pe = tl.full([BLOCK_DPE], float("-inf"), dtype=tl.float32)

    # Iterate through tokens in this page to find raw min/max
    for token_offset in range(0, page_num_tokens):
        token_idx = page_start_token + token_offset

        # Get page number and location for this token
        kv_page_number = tl.load(
            Req_to_tokens
            + stride_req_to_tokens_b * cur_batch_req_idx
            + token_idx // PAGE_SIZE,
            mask=token_idx < cur_batch_seq_len,
            other=0,
        )
        kv_loc = kv_page_number * PAGE_SIZE + token_idx % PAGE_SIZE

        # Load key vector (main part)
        offs_buf_k = kv_loc * stride_buf_kbs + offs_d
        k = tl.load(
            K_Buffer + offs_buf_k,
            mask=mask_d,
            other=0.0,
        )

        # Update min/max for main part
        raw_mins = tl.minimum(raw_mins, k)
        raw_maxs = tl.maximum(raw_maxs, k)

        # Load and update PE part if present
        if BLOCK_DPE > 0:
            offs_buf_kpe = kv_loc * stride_buf_kbs + offs_dpe
            kpe = tl.load(
                K_Buffer + offs_buf_kpe,
                mask=mask_dpe,
                other=0.0,
            )
            raw_mins_pe = tl.minimum(raw_mins_pe, kpe)
            raw_maxs_pe = tl.maximum(raw_maxs_pe, kpe)

    # Select the strategy from the config (main part).
    if USE_ROBUST_BOUNDS:
        # Robust strategy: based on the center and the mean distance to it.
        centers = (raw_maxs + raw_mins) / 2.0

        # Second pass: compute average distance from center
        dists_sum = tl.zeros([BLOCK_DMODEL], dtype=tl.float32)

        for token_offset in range(0, page_num_tokens):
            token_idx = page_start_token + token_offset

            kv_page_number = tl.load(
                Req_to_tokens
                + stride_req_to_tokens_b * cur_batch_req_idx
                + token_idx // PAGE_SIZE,
                mask=token_idx < cur_batch_seq_len,
                other=0,
            )
            kv_loc = kv_page_number * PAGE_SIZE + token_idx % PAGE_SIZE

            offs_buf_k = kv_loc * stride_buf_kbs + offs_d
            k = tl.load(
                K_Buffer + offs_buf_k,
                mask=mask_d,
                other=0.0,
            )

            # Accumulate absolute distance from center
            dists_sum += tl.abs(k - centers)

        # Compute average distance
        avg_dists = dists_sum / page_num_tokens

        # Compute robust bounds
        k_mins = centers - avg_dists
        k_maxs = centers + avg_dists
    else:
        # Use the raw min/max directly.
        k_mins = raw_mins
        k_maxs = raw_maxs

    # Handle the PE part (if present).
    if BLOCK_DPE > 0:
        if USE_ROBUST_BOUNDS:
            centers_pe = (raw_maxs_pe + raw_mins_pe) / 2.0
            dists_sum_pe = tl.zeros([BLOCK_DPE], dtype=tl.float32)

            for token_offset in range(0, page_num_tokens):
                token_idx = page_start_token + token_offset

                kv_page_number = tl.load(
                    Req_to_tokens
                    + stride_req_to_tokens_b * cur_batch_req_idx
                    + token_idx // PAGE_SIZE,
                    mask=token_idx < cur_batch_seq_len,
                    other=0,
                )
                kv_loc = kv_page_number * PAGE_SIZE + token_idx % PAGE_SIZE

                offs_buf_kpe = kv_loc * stride_buf_kbs + offs_dpe
                kpe = tl.load(
                    K_Buffer + offs_buf_kpe,
                    mask=mask_dpe,
                    other=0.0,
                )

                dists_sum_pe += tl.abs(kpe - centers_pe)

            avg_dists_pe = dists_sum_pe / page_num_tokens
            k_mins_pe = centers_pe - avg_dists_pe
            k_maxs_pe = centers_pe + avg_dists_pe
        else:
            k_mins_pe = raw_mins_pe
            k_maxs_pe = raw_maxs_pe

    # Store results (main part)
    offs_mins = cur_batch * stride_mins_b + cur_page * stride_mins_p + offs_d
    offs_maxs = cur_batch * stride_maxs_b + cur_page * stride_maxs_p + offs_d

    tl.store(Page_Mins + offs_mins, k_mins, mask=mask_d)
    tl.store(Page_Maxs + offs_maxs, k_maxs, mask=mask_d)

    # Store results (PE part)
    if BLOCK_DPE > 0:
        offs_mins_pe = cur_batch * stride_mins_b + cur_page * stride_mins_p + offs_dpe
        offs_maxs_pe = cur_batch * stride_maxs_b + cur_page * stride_maxs_p + offs_dpe

        tl.store(Page_Mins + offs_mins_pe, k_mins_pe, mask=mask_dpe)
        tl.store(Page_Maxs + offs_maxs_pe, k_maxs_pe, mask=mask_dpe)


@triton.jit
def _estimate_page_scores_kernel(
    Q,
    Page_Mins,
    Page_Maxs,
    Page_Scores,
    B_Seqlen,
    stride_qbs,
    stride_qh,
    stride_mins_b,
    stride_mins_p,
    stride_maxs_b,
    stride_maxs_p,
    stride_scores_b,
    stride_scores_h,
    stride_scores_p,
    q_head_num: tl.constexpr,
    sm_scale: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DPE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    Lk: tl.constexpr,
):
    """
    Estimate page importance scores based on Q and page digest.

    Supports PE (Position Encoding):
    - Q layout: [main_part (BLOCK_DMODEL), pe_part (BLOCK_DPE)]
    - Page_Mins/Maxs layout: [main_part (BLOCK_DMODEL), pe_part (BLOCK_DPE)]
    - Computes score = (Q_main·K_main + Q_pe·K_pe) * sm_scale

    For each (batch, head, page), compute upper bound of attention scores
    by choosing min or max based on query sign.

    Grid: (batch, num_heads, max_num_pages)
    """
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)
    cur_page = tl.program_id(2)

    if cur_head >= q_head_num:
        return

    cur_batch_seq_len = tl.load(B_Seqlen + cur_batch)
    num_pages = (cur_batch_seq_len + PAGE_SIZE - 1) // PAGE_SIZE

    if cur_page >= num_pages:
        return

    # Load query vector (main part)
    offs_d = tl.arange(0, BLOCK_DMODEL)
    mask_d = offs_d < Lk

    offs_q = cur_batch * stride_qbs + cur_head * stride_qh + offs_d
    q = tl.load(Q + offs_q, mask=mask_d, other=0.0)

    # Load page min/max (main part)
    offs_mins = cur_batch * stride_mins_b + cur_page * stride_mins_p + offs_d
    offs_maxs = cur_batch * stride_maxs_b + cur_page * stride_maxs_p + offs_d

    k_mins = tl.load(Page_Mins + offs_mins, mask=mask_d, other=0.0)
    k_maxs = tl.load(Page_Maxs + offs_maxs, mask=mask_d, other=0.0)

    # Choose min or max based on query sign to maximize dot product (main part)
    k_selected = tl.where(q > 0, k_maxs, k_mins)

    # Compute dot product (upper bound of attention score for main part)
    score = tl.sum(q * k_selected)

    # Handle PE part if present
    if BLOCK_DPE > 0:
        offs_dpe = BLOCK_DMODEL + tl.arange(0, BLOCK_DPE)
        mask_dpe = offs_dpe < Lk

        # Load query PE part
        offs_qpe = cur_batch * stride_qbs + cur_head * stride_qh + offs_dpe
        qpe = tl.load(Q + offs_qpe, mask=mask_dpe, other=0.0)

        # Load page min/max PE part
        offs_mins_pe = cur_batch * stride_mins_b + cur_page * stride_mins_p + offs_dpe
        offs_maxs_pe = cur_batch * stride_maxs_b + cur_page * stride_maxs_p + offs_dpe

        k_mins_pe = tl.load(Page_Mins + offs_mins_pe, mask=mask_dpe, other=0.0)
        k_maxs_pe = tl.load(Page_Maxs + offs_maxs_pe, mask=mask_dpe, other=0.0)

        # Choose min or max based on query sign (PE part)
        k_selected_pe = tl.where(qpe > 0, k_maxs_pe, k_mins_pe)

        # Add PE contribution to score
        score += tl.sum(qpe * k_selected_pe)

    # Apply sm_scale to the final score
    score = score * sm_scale

    # Store result
    offs_score = (
        cur_batch * stride_scores_b
        + cur_head * stride_scores_h
        + cur_page * stride_scores_p
    )
    tl.store(Page_Scores + offs_score, score)


def _create_sparse_mask_gpu(
    page_scores: torch.Tensor,
    b_seq_len: torch.Tensor,
    key_top_count: int,
    critical_top_count: int,
    ambient_head_count: int,
    page_size: int,
) -> torch.Tensor:
    """
    Create sparse mask on GPU using vectorized operations (no batch loops).

    This function uses GPU-friendly operations to create the sparse mask:
    - Computes estimated importance from page_scores (attention weights or QK scores)
    - argsort + rank-based masking for variable-length top-k
    - Boolean masks for special pages handling
    - repeat_interleave for page-to-token mapping

    Args:
        page_scores: [batch, num_heads, max_num_pages]
        b_seq_len: [batch]
        key_top_count: Number of key tokens to keep (absolute count, will be converted to pages)
        critical_top_count: Number of critical tokens (absolute count, will be converted to pages)
                        NOTE: This includes special pages (last, second-to-last)
        ambient_head_count: Number of Q heads to keep for non-critical pages (absolute count)
        page_size: Page size for sparsification


    Returns:
        mask: [batch, num_heads, max_seq_len] with True for selected, False for masked
    """

    batch, num_heads, max_num_pages = page_scores.shape
    device = page_scores.device

    # Compute number of pages per batch [batch]
    num_pages_per_batch = (b_seq_len + page_size - 1) // page_size
    max_seq_len = torch.max(b_seq_len).item()

    # Convert token counts to page counts
    # key_top_count is number of tokens, convert to number of pages
    num_pages_to_select_from_count = (key_top_count + page_size - 1) // page_size
    # critical_top_count is number of tokens, convert to number of pages
    num_critical_pages_from_count = (critical_top_count + page_size - 1) // page_size

    # Compute per-(head, page) estimated importance used for page selection.
    #
    # NOTE(intentional asymmetry): the static mask path here uses "qk_score"
    # (raw pre-softmax QK), while the AutoTuner (autotuner.py,
    # SPARSE_IMPORTANCE_METHOD) defaults to "attention_weight" (post-softmax).
    # This is not an oversight — the pairing was chosen empirically because it
    # yields the highest accuracy in our experiments. Do not "unify" the two
    # without re-running the sweep.
    estimated_importance, valid_mask = compute_estimated_importance(
        page_scores, b_seq_len, page_size, method="qk_score"
    )

    # Step 1: Compute page importance (sum of estimated importance across all heads) [batch, max_num_pages]
    page_importance = estimated_importance.sum(dim=1)  # [batch, max_num_pages]

    # Step 2: Create special pages mask [batch, max_num_pages]
    # Special pages: last page (num_pages-1), second-to-last page (num_pages-2)
    # NOTE: Special pages are always treated as critical pages (use all Q heads)
    page_indices = torch.arange(max_num_pages, device=device).unsqueeze(
        0
    )  # [1, max_num_pages]
    num_pages_expanded = num_pages_per_batch.unsqueeze(1)  # [batch, 1]

    special_mask = (page_indices == num_pages_expanded - 1) | (
        page_indices == num_pages_expanded - 2
    )
    special_mask = special_mask & (
        page_indices < num_pages_expanded
    )  # [batch, max_num_pages]

    # Step 3: Select top pages using argsort + rank-based masking
    # Use absolute page count (converted from token count)
    # Clamp to ensure we don't select more pages than available
    num_pages_to_select = torch.minimum(
        torch.full_like(num_pages_per_batch, num_pages_to_select_from_count),
        num_pages_per_batch,
    )  # [batch]
    num_pages_to_select = torch.clamp(num_pages_to_select, min=0)  # [batch]

    # Exclude special pages from importance-based selection by setting their importance to -inf
    # This ensures special pages are not selected again (they are already auto-selected)
    page_importance_for_selection = page_importance.clone()
    page_importance_for_selection[special_mask] = float("-inf")

    # Get ranks using argsort (higher importance = lower rank)
    # argsort in descending order
    sorted_indices = torch.argsort(
        page_importance_for_selection, dim=1, descending=True, stable=True
    )  # [batch, max_num_pages]
    ranks = torch.argsort(
        sorted_indices, dim=1, stable=True
    )  # [batch, max_num_pages] - rank of each page

    # Compute how many non-special pages to select
    num_special_pages = special_mask.sum(dim=1)  # [batch]
    num_remaining_to_select = torch.clamp(
        num_pages_to_select - num_special_pages, min=0
    )  # [batch]

    # Create mask for selected non-special pages
    selected_remaining_mask = ranks < num_remaining_to_select.unsqueeze(
        1
    )  # [batch, max_num_pages]
    selected_remaining_mask = (
        selected_remaining_mask & ~special_mask
    )  # Exclude special pages

    # All selected pages (special + selected remaining)
    all_selected_pages_mask = (
        special_mask | selected_remaining_mask
    )  # [batch, max_num_pages]

    # Step 4: Determine critical pages (top importance among selected remaining pages)
    # Use absolute page count (converted from token count)
    # So we need to select num_critical_pages_total additional critical pages
    num_critical_pages_total = torch.minimum(
        torch.full_like(num_pages_per_batch, num_critical_pages_from_count),
        num_pages_per_batch,
    )  # [batch]
    num_critical_pages_total = torch.clamp(num_critical_pages_total, min=0)  # [batch]
    # num_remaining_critical = torch.clamp(
    #     num_critical_pages_total - num_special_pages, min=0
    # )  # [batch] - additional critical pages to select (excluding special pages)
    num_remaining_critical = num_critical_pages_total

    # Among selected_remaining pages, find top ones for critical
    page_importance_for_critical = page_importance.clone()
    page_importance_for_critical[~selected_remaining_mask] = float("-inf")

    sorted_indices_critical = torch.argsort(
        page_importance_for_critical, dim=1, descending=True, stable=True
    )
    ranks_critical = torch.argsort(sorted_indices_critical, dim=1, stable=True)

    critical_pages_mask = ranks_critical < num_remaining_critical.unsqueeze(
        1
    )  # [batch, max_num_pages]
    critical_pages_mask = (
        critical_pages_mask & selected_remaining_mask
    )  # Only from selected remaining

    # Combine critical and special pages
    critical_or_special_mask = special_mask | critical_pages_mask  # [batch, max_num_pages]
    non_critical_mask = selected_remaining_mask & ~critical_pages_mask  # [batch, max_num_pages]

    # Step 5: For non-critical pages, select top heads per page
    # Use absolute count instead of ratio
    # Clamp to ensure we don't select more heads than available
    num_heads_to_select = max(0, min(ambient_head_count, num_heads))

    # Get top heads for each non-critical page [batch, max_num_pages, num_heads]
    # Use estimated_importance for head selection (consistent with the AutoTuner's candidate evaluation)
    head_ranks = torch.argsort(
        torch.argsort(estimated_importance, dim=1, descending=True, stable=True),
        dim=1,
        stable=True,
    )  # [batch, num_heads, max_num_pages]
    head_ranks = head_ranks.permute(0, 2, 1)  # [batch, max_num_pages, num_heads]

    # Create head selection mask for non-critical pages
    head_selected_mask = (
        head_ranks < num_heads_to_select
    )  # [batch, max_num_pages, num_heads]

    # Step 6: Create final page-level mask [batch, num_heads, max_num_pages]
    # For critical/special pages: all heads are selected
    # For non-critical pages: only top heads are selected
    # For unselected pages: no heads are selected

    page_mask = torch.zeros(
        batch, num_heads, max_num_pages, dtype=torch.bool, device=device
    )

    # Critical or special pages: all heads
    critical_or_special_expanded = critical_or_special_mask.unsqueeze(1).expand(
        -1, num_heads, -1
    )  # [batch, num_heads, max_num_pages]
    page_mask = page_mask | critical_or_special_expanded

    # Non-critical pages: selected heads only
    non_critical_expanded = non_critical_mask.unsqueeze(1).expand(
        -1, num_heads, -1
    )  # [batch, num_heads, max_num_pages]
    head_selected_expanded = head_selected_mask.permute(
        0, 2, 1
    )  # [batch, num_heads, max_num_pages]
    page_mask = page_mask | (non_critical_expanded & head_selected_expanded)

    # Step 7: Expand page mask to token mask using repeat_interleave
    # [batch, num_heads, max_num_pages] -> [batch, num_heads, max_num_pages * page_size]
    token_mask = page_mask.repeat_interleave(
        page_size, dim=2
    )  # [batch, num_heads, max_num_pages * page_size]

    # Trim to max_seq_len
    token_mask = token_mask[:, :, :max_seq_len]  # [batch, num_heads, max_seq_len]

    # Step 8: Apply sequence length mask (tokens beyond seq_len should be masked)
    seq_len_mask = torch.arange(max_seq_len, device=device).unsqueeze(
        0
    ) < b_seq_len.unsqueeze(
        1
    )  # [batch, max_seq_len]
    seq_len_mask = seq_len_mask.unsqueeze(1)  # [batch, 1, max_seq_len]
    token_mask = token_mask & seq_len_mask

    return token_mask


def tilesparse_decode_attention_fwd_grouped(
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
    Sparse Plain Grouped Query Attention forward pass.

    This function implements sparse attention with the following steps:
    0. Compute sparse mask based on Q and K (before QK computation)
       - Compute page digest (min/max) for K cache
       - Estimate page importance scores
       - Select top pages and heads based on budget
    1. Query-Key dot product computation
    2. Apply sparse mask to QK scores
    3. Softmax normalization
    4. Attention-Value multiplication

    Args:
        q: Query tensor [batch, num_heads, head_dim]
        k_buffer: Key cache buffer [num_blocks, page_size, num_kv_heads, head_dim]
        v_buffer: Value cache buffer [num_blocks, page_size, num_kv_heads, head_dim]
        o: Output tensor [batch, num_heads, head_dim]
        lse: Log-sum-exp tensor [batch, num_heads] (unused in sparse plain version)
        req_to_token: Token mapping for paged attention [batch, max_blocks_per_seq]
        b_seq_len: Sequence lengths per batch [batch]
        attn_logits: Attention logits buffer (unused)
        num_kv_splits: Number of KV splits (unused)
        sm_scale: Attention scaling factor (1/sqrt(head_dim))
        page_size: Page size for paged attention
        logit_cap: Logit capping value (0 to disable)
    """
    global sparse_config, config_loader

    if config_loader is None:
        config_loader = get_shared_config_loader(CONFIG_PATH)
    sparse_config = config_loader.get_config()
    config_version = config_loader.get_version()

    attn_context = get_current_context()
    if attn_context is None:
        raise RuntimeError(
            "TileSparse (TILESPARSE_MLA) requires a per-layer attention context, "
            "which is only injected by DeepSeek V2/V3 (via attention_dump_context "
            "in deepseek_v2.py). This backend currently supports those models "
            "only; other MLA models will not provide the layer index it needs."
        )
    layer_idx = attn_context.layer_idx

    # Get sparse parameters (will be overridden by dynamic sparse if enabled)
    key_top_count = sparse_config.key_top_count
    critical_top_count = sparse_config.critical_top_count
    ambient_head_count = sparse_config.ambient_head_count

    # Check if sparsification is needed
    # If any count is None, it means no sparsification for that dimension
    # Dynamic sparse is also disabled for first 2 layers
    if (
        key_top_count is None
        and ambient_head_count is None
        and not sparse_config.autotuner_enabled
    ) or (layer_idx < 2):
        # No sparsification needed, use plain implementation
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

    # STEP 0: Compute sparse mask
    batch, head_num = q.shape[0], q.shape[1]
    Lk = k_buffer.shape[-1]
    max_seq_len = torch.max(b_seq_len).item()
    max_num_pages = (max_seq_len + page_size - 1) // page_size

    # Get layer manager for dynamic sparse (always get to track iterations)
    layer_manager = LayerManagerRegistry.get_manager(layer_idx, head_num, page_size)

    # Optionally time the sparse-attention stages with CUDA events. This is
    # instrumentation for development only: it is off by default (set
    # TILESPARSE_TIMING=1 to enable) because it forces a per-interval
    # torch.cuda.synchronize() on the decode hot path.
    global _last_print_time
    current_time = time.time()
    should_print = (
        _ENABLE_TIMING and (current_time - _last_print_time) >= _PRINT_INTERVAL
    )

    # Initialize events only when we are going to print.
    if should_print:
        start_event = torch.cuda.Event(enable_timing=True)
        alloc_event = torch.cuda.Event(enable_timing=True)
        digest_event = torch.cuda.Event(enable_timing=True)
        score_event = torch.cuda.Event(enable_timing=True)
        mask_event = torch.cuda.Event(enable_timing=True)
        attn_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()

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
    page_mins = torch.zeros(
        (batch, max_num_pages, Lk),
        dtype=torch.float32,
        device=q.device,
    )
    page_maxs = torch.zeros(
        (batch, max_num_pages, Lk),
        dtype=torch.float32,
        device=q.device,
    )

    if should_print:
        alloc_event.record()

    # STEP 0.1: Compute page digest (min/max)
    grid_digest = (batch, max_num_pages)
    _compute_page_digest_kernel[grid_digest](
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
        USE_ROBUST_BOUNDS=USE_ROBUST_BOUNDS,
        num_warps=4,
        num_stages=2,
    )

    if should_print:
        digest_event.record()

    # Allocate tensor for page scores
    page_scores = torch.zeros(
        (batch, head_num, max_num_pages),
        dtype=torch.float32,
        device=q.device,
    )

    # STEP 0.2: Estimate page scores
    grid_scores = (batch, head_num, max_num_pages)
    _estimate_page_scores_kernel[grid_scores](
        q,
        page_mins,
        page_maxs,
        page_scores,
        b_seq_len,
        q.stride(0),
        q.stride(1),
        page_mins.stride(0),
        page_mins.stride(1),
        page_maxs.stride(0),
        page_maxs.stride(1),
        page_scores.stride(0),
        page_scores.stride(1),
        page_scores.stride(2),
        q_head_num=head_num,
        sm_scale=sm_scale,
        BLOCK_DMODEL=BLOCK_DMODEL,
        BLOCK_DPE=BLOCK_DPE,
        PAGE_SIZE=page_size,
        Lk=Lk,
        num_warps=4,
        num_stages=2,
    )

    if should_print:
        score_event.record()

    # ========== DYNAMIC SPARSE CONFIGURATION ==========
    # Check if dynamic sparse evaluation should be triggered
    if sparse_config.autotuner_enabled and layer_manager.should_update(
        sparse_config, config_version
    ):

        # Generate candidate configurations
        candidates = generate_candidates(sparse_config, head_num, page_size)

        if candidates:
            # Evaluate candidates to find the best one
            # Pass layer_idx for detailed logging of coverage comparison
            best_candidate = evaluate_candidates(
                candidates,
                page_scores,
                b_seq_len,
                page_size,
                layer_idx=layer_idx,
                verbose=True,  # Enable detailed coverage comparison logging
            )
            # Update the layer manager with the best candidate
            layer_manager.update_candidate(best_candidate, config_version)

    # Get sparse parameters from layer manager (dynamic) or fall back to static config
    if sparse_config.autotuner_enabled:
        key_top_count, critical_top_count, ambient_head_count = layer_manager.get_sparse_params(
            sparse_config
        )

    # Increment iteration counter
    layer_manager.step()

    # STEP 0.3: Create sparse mask on GPU (vectorized, no batch loops)
    # Handle None values: None means no sparsification (use all available)
    # For key_top_count: use max_seq_len (all tokens) if None
    # For critical_top_count: use max_seq_len (all tokens) if None
    # For ambient_head_count: use head_num (all heads) if None
    actual_key_top_count = (
        key_top_count if key_top_count is not None else int(max_seq_len)
    )
    actual_critical_top_count = (
        critical_top_count if critical_top_count is not None else int(max_seq_len)
    )
    actual_ambient_head_count = (
        ambient_head_count if ambient_head_count is not None else int(head_num)
    )

    sparse_mask = _create_sparse_mask_gpu(
        page_scores,
        b_seq_len,
        actual_key_top_count,
        actual_critical_top_count,
        actual_ambient_head_count,
        page_size,
    )

    if should_print:
        mask_event.record()

    # Use plain implementation with sparse mask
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

    if should_print:
        attn_event.record()
        end_event.record()

        # Wait for all events to complete.
        torch.cuda.synchronize()

        # Per-stage durations (milliseconds).
        time_alloc = start_event.elapsed_time(alloc_event)
        time_digest = alloc_event.elapsed_time(digest_event)
        time_score = digest_event.elapsed_time(score_event)
        time_mask = score_event.elapsed_time(mask_event)
        time_attn = mask_event.elapsed_time(attn_event)
        time_total = start_event.elapsed_time(end_event)

        # Percentages of the total.
        if time_total > 0:
            pct_alloc = (time_alloc / time_total) * 100
            pct_digest = (time_digest / time_total) * 100
            pct_score = (time_score / time_total) * 100
            pct_mask = (time_mask / time_total) * 100
            pct_attn = (time_attn / time_total) * 100

            logger.info(
                f"[Sparse Attention Timing] Total: {time_total:.3f}ms | "
                f"Alloc: {time_alloc:.3f}ms ({pct_alloc:.1f}%) | "
                f"Digest: {time_digest:.3f}ms ({pct_digest:.1f}%) | "
                f"Score: {time_score:.3f}ms ({pct_score:.1f}%) | "
                f"Mask: {time_mask:.3f}ms ({pct_mask:.1f}%) | "
                f"Attention: {time_attn:.3f}ms ({pct_attn:.1f}%)"
            )

        # Update the last-print timestamp.
        _last_print_time = current_time
