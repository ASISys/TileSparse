# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Sparse Candidate Evaluation Module

This module provides functions for generating and evaluating sparse configuration
candidates using efficient GPU-parallel operations.

Key features:
- Candidate generation from Cartesian product of ambient_head_count and critical_top_count options
- GPU-parallel evaluation using prefix sum optimization
- Attention weight (softmax) based coverage calculation
"""

import logging
import os
from typing import List, Tuple, Optional, Dict, Any, Callable

import torch

from .dynamic_sparse_manager import SparseCandidate
from .sparse_config import SparseConfig, min_active_head_count

logger = logging.getLogger(__name__)


# Environment variable to control importance estimation method
# "attention_weight": Use softmax attention weights
# "qk_score": Use raw QK scores (before softmax)
IMPORTANCE_METHOD = os.getenv("SPARSE_IMPORTANCE_METHOD", "attention_weight")


def align_to_page_size(value: int, page_size: int) -> int:
    """
    Align a value up to the nearest multiple of page_size.

    Args:
        value: Value to align
        page_size: Page size for alignment

    Returns:
        Aligned value (ceiling to page_size multiple)
    """
    return ((value + page_size - 1) // page_size) * page_size


def align_to_head_block(value: int, block_size: int = 16) -> int:
    """
    Align a value up to the nearest multiple of head block size.

    Args:
        value: Value to align
        block_size: Block size for alignment (default 16)

    Returns:
        Aligned value (ceiling to block_size multiple)
    """
    return ((value + block_size - 1) // block_size) * block_size


def generate_candidates(
    config: SparseConfig,
    total_head_count: int,
    page_size: int,
) -> List[SparseCandidate]:
    """
    Generate candidate sparse configurations from config options.

    For each combination of ambient_head_count and critical_top_count options,
    computes the corresponding key_top_count using the budget formula:

        key_top_count = critical_top_count + (token_budget - critical_top_count) * (total_head_count / ambient_head_count)

    Note: key_top_count is NOT limited to max_seq_len because the current
    batch's max_seq_len doesn't represent future batches.

    Args:
        config: Sparse configuration with dynamic sparse options
        total_head_count: Total number of Q heads in this layer
        page_size: Page size for key/critical alignment

    Returns:
        List of valid SparseCandidate configurations
    """
    if not config.autotuner_enabled or config.token_budget is None:
        return []

    candidates = []
    token_budget = config.token_budget

    ridge_min_heads = min_active_head_count()
    for head_opt in config.ambient_head_count_options:
        # Align ambient_head_count up to the kernel's head-block granularity (4) and
        # cap at total_head_count.
        ambient_head_count = min(align_to_head_block(head_opt, block_size=4), total_head_count)
        if ambient_head_count == 0:
            continue
        # Ambient-Tier heads below the ridge point stay memory-bound (Eq. (3));
        # the paper's A100 search space uses {80, 96, 112} >= tau_hw/2 = 78.
        if 0 < ambient_head_count < ridge_min_heads:
            logger.warning(
                "ambient_head_count=%d is below the hardware ridge floor "
                "(tau_hw*m_kv/2=%d); this Ambient Tier stays memory-bound and "
                "reclaims no latency (TileSparse paper Eq. (3)).",
                ambient_head_count,
                ridge_min_heads,
            )

        for critical_opt in config.critical_top_count_options:
            # Align critical_top_count to page_size
            critical_top_count = align_to_page_size(critical_opt, page_size)

            # Compute key_top_count from budget formula:
            # token_budget = critical + (key - critical) * (head / total_head)
            # Rearranging: key = critical + (budget - critical) * (total_head / head)
            budget_minus_critical = token_budget - critical_top_count
            if budget_minus_critical < 0:
                # Invalid: critical alone exceeds budget
                continue

            key_raw = critical_top_count + budget_minus_critical * (total_head_count / ambient_head_count)
            key_top_count = align_to_page_size(int(key_raw), page_size)

            # Ensure key_top_count >= critical_top_count
            if key_top_count < critical_top_count:
                continue

            candidates.append(SparseCandidate(
                key_top_count=key_top_count,
                critical_top_count=critical_top_count,
                ambient_head_count=ambient_head_count,
            ))

    return candidates


def compute_estimated_importance(
    page_scores: torch.Tensor,
    b_seq_len: torch.Tensor,
    page_size: int,
    method: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute estimated importance from page scores.

    This function can compute importance in two ways:
    1. "attention_weight": Apply softmax to get attention weights
    2. "qk_score": Use raw QK scores directly (before softmax)

    Args:
        page_scores: Raw page scores [batch, num_heads, max_num_pages]
        b_seq_len: Sequence lengths per batch [batch]
        page_size: Page size for computing num_pages
        method: Importance estimation method ("attention_weight" or "qk_score")
                If None, uses IMPORTANCE_METHOD environment variable

    Returns:
        Tuple of:
        - estimated_importance: Estimated importance values [batch, num_heads, max_num_pages]
        - valid_mask: Boolean mask for valid pages [batch, 1, max_num_pages]
    """
    if method is None:
        method = IMPORTANCE_METHOD

    batch, num_heads, max_num_pages = page_scores.shape
    device = page_scores.device

    # Compute number of valid pages per batch
    num_pages_per_batch = (b_seq_len + page_size - 1) // page_size  # [batch]

    # Create valid page mask
    page_indices = torch.arange(max_num_pages, device=device)[None, None, :]  # [1, 1, P]
    valid_mask = page_indices < num_pages_per_batch[:, None, None]  # [batch, 1, P]

    # Mask invalid pages with -inf before softmax
    masked_scores = page_scores.clone()
    masked_scores[~valid_mask.expand_as(masked_scores)] = float('-inf')

    if method == "qk_score":
        # Use raw QK scores directly
        estimated_importance = masked_scores.clone()
        estimated_importance[~valid_mask.expand_as(estimated_importance)] = (
            torch.finfo(estimated_importance.dtype).min / 2
        )
    else:  # "attention_weight"
        # Compute softmax attention weights
        estimated_importance = torch.softmax(masked_scores, dim=-1)
        # Zero out invalid positions (softmax may produce NaN for all -inf rows)
        estimated_importance[~valid_mask.expand_as(estimated_importance)] = 0.0

    return estimated_importance, valid_mask


def prepare_sorted_data(
    estimated_importance: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sort estimated importance by page importance and compute head ranks.

    Args:
        estimated_importance: Estimated importance values [batch, num_heads, max_num_pages]
                             (can be attention weights or QK scores)

    Returns:
        Tuple of:
        - sorted_importance: Importance values sorted by page importance [B, H, P]
        - sorted_head_ranks: Head ranks within each page after sorting [B, H, P]
        - sorted_page_indices: Original page indices after sorting [B, P]
    """
    batch, num_heads, max_num_pages = estimated_importance.shape
    device = estimated_importance.device

    # Compute page importance (sum of estimated_importance across all heads)
    page_importance = estimated_importance.sum(dim=1)  # [batch, max_num_pages]

    # Sort pages by importance (descending)
    sorted_page_indices = torch.argsort(page_importance, dim=1, descending=True, stable=True)
    # [batch, max_num_pages]

    # Reorder importance values according to sorted page order
    # sorted_importance[b, h, i] = estimated_importance[b, h, sorted_page_indices[b, i]]
    batch_indices = torch.arange(batch, device=device)[:, None, None]  # [B, 1, 1]
    head_indices = torch.arange(num_heads, device=device)[None, :, None]  # [1, H, 1]
    sorted_page_indices_expanded = sorted_page_indices[:, None, :].expand(-1, num_heads, -1)
    # [B, H, P]

    sorted_importance = estimated_importance[
        batch_indices, head_indices, sorted_page_indices_expanded
    ]
    # [batch, num_heads, max_num_pages]

    # Compute head ranks for each page (which heads have highest importance)
    # head_ranks[b, h, p] = rank of head h for page p (0 = highest importance)
    head_ranks_per_page = torch.argsort(
        torch.argsort(estimated_importance, dim=1, descending=True, stable=True),
        dim=1,
        stable=True,
    )  # [batch, num_heads, max_num_pages]

    # Reorder head ranks to match sorted page order
    sorted_head_ranks = head_ranks_per_page[batch_indices, head_indices, sorted_page_indices_expanded]
    # [batch, num_heads, max_num_pages]

    return sorted_importance, sorted_head_ranks, sorted_page_indices


def evaluate_candidates_fully_parallel(
    candidates: List[SparseCandidate],
    sorted_importance: torch.Tensor,
    sorted_head_ranks: torch.Tensor,
    page_size: int,
) -> SparseCandidate:
    """
    Evaluate all candidates in parallel using GPU tensor operations.

    This function uses broadcasting to compute coverage for all candidates
    simultaneously, avoiding Python loops for performance.

    The mask logic:
    - Critical pages (page_idx < critical_page_count): All heads are selected
    - Non-critical selected pages (critical_page_count <= page_idx < key_page_count):
      Only top ambient_head_count heads are selected

    Args:
        candidates: List of candidate configurations to evaluate
        sorted_importance: Importance values sorted by page importance [B, H, P]
                          (can be attention weights or QK scores)
        sorted_head_ranks: Head ranks within each sorted page [B, H, P]
        page_size: Page size for converting token counts to page counts

    Returns:
        Best candidate with highest estimated coverage
    """
    if not candidates:
        raise ValueError("No candidates to evaluate")

    num_candidates = len(candidates)
    batch, num_heads, max_num_pages = sorted_importance.shape
    device = sorted_importance.device

    # Convert candidate parameters to tensors for parallel computation
    # Shape: [C, 1, 1, 1] for broadcasting with [B, H, P]
    key_page_counts = torch.tensor(
        [(c.key_top_count + page_size - 1) // page_size for c in candidates],
        device=device,
        dtype=torch.long,
    )[:, None, None, None]  # [C, 1, 1, 1]

    critical_page_counts = torch.tensor(
        [(c.critical_top_count + page_size - 1) // page_size for c in candidates],
        device=device,
        dtype=torch.long,
    )[:, None, None, None]  # [C, 1, 1, 1]

    ambient_head_counts = torch.tensor(
        [c.ambient_head_count for c in candidates],
        device=device,
        dtype=torch.long,
    )[:, None, None, None]  # [C, 1, 1, 1]

    # Page index for broadcasting: [1, 1, 1, P]
    page_idx = torch.arange(max_num_pages, device=device)[None, None, None, :]

    # Build masks for all candidates simultaneously
    # [C, 1, 1, P] broadcasted comparisons

    # Critical pages: all heads selected (page_idx < critical_page_count)
    is_critical_page = page_idx < critical_page_counts  # [C, 1, 1, P]

    # Selected pages: page_idx < key_page_count
    is_selected_page = page_idx < key_page_counts  # [C, 1, 1, P]

    # Non-critical selected pages
    is_non_critical_page = is_selected_page & ~is_critical_page  # [C, 1, 1, P]

    # Head selection: sorted_head_ranks < ambient_head_count
    # sorted_head_ranks: [B, H, P] -> [1, B, H, P]
    sorted_head_ranks_expanded = sorted_head_ranks[None, :, :, :]  # [1, B, H, P]
    is_head_selected = sorted_head_ranks_expanded < ambient_head_counts  # [C, B, H, P]

    # Final mask: critical pages (all heads) OR (non-critical pages AND head selected)
    # is_critical_page: [C, 1, 1, P] -> broadcasts to [C, B, H, P]
    # is_non_critical_page: [C, 1, 1, P] -> broadcasts to [C, B, H, P]
    final_mask = is_critical_page | (is_non_critical_page & is_head_selected)  # [C, B, H, P]

    # Compute importance sum for all candidates
    # sorted_importance: [B, H, P] -> [1, B, H, P]
    sorted_importance_expanded = sorted_importance[None, :, :, :]  # [1, B, H, P]

    # Selected importance values per candidate (sum, not normalized)
    # We use absolute sum instead of coverage ratio because:
    # - For attention_weight: sum represents total attention mass (always positive)
    # - For qk_score: sum represents total score (can be negative, but higher is better)
    selected_importance_sum = (sorted_importance_expanded * final_mask.float()).sum(
        dim=(1, 2, 3)
    )  # [C]

    # Find best candidate (highest sum)
    best_idx: int = torch.argmax(selected_importance_sum).item()

    # Store the importance sum in estimated_coverage field
    # Note: For attention_weight mode, this can be converted to coverage ratio by dividing by total
    # For qk_score mode, this is just the absolute sum (not a ratio)
    importance_sums_cpu = selected_importance_sum.cpu().tolist()
    for i, candidate in enumerate(candidates):
        candidate.estimated_coverage = importance_sums_cpu[i]

    return candidates[best_idx]


def evaluate_candidates(
    candidates: List[SparseCandidate],
    page_scores: torch.Tensor,
    b_seq_len: torch.Tensor,
    page_size: int,
    layer_idx: int = -1,
    verbose: bool = True,
    importance_method: Optional[str] = None,
) -> SparseCandidate:
    """
    Main entry point for evaluating sparse candidates.

    This function:
    1. Computes estimated importance from page scores
       (using either attention weights or raw QK scores)
    2. Sorts data by page importance
    3. Evaluates all candidates in parallel
    4. Logs coverage comparison for all candidates

    Args:
        candidates: List of candidate configurations
        page_scores: Raw page scores [batch, num_heads, max_num_pages]
        b_seq_len: Sequence lengths per batch [batch]
        page_size: Page size
        layer_idx: Layer index for logging (default -1 means unknown)
        verbose: Whether to print detailed coverage comparison (default True)
        importance_method: Importance estimation method ("attention_weight" or "qk_score")
                          If None, uses IMPORTANCE_METHOD environment variable

    Returns:
        Best candidate with highest estimated coverage
    """
    if not candidates:
        raise ValueError("No candidates to evaluate")

    # Step 1: Compute estimated importance (attention weights or QK scores)
    estimated_importance, _ = compute_estimated_importance(
        page_scores, b_seq_len, page_size, method=importance_method
    )

    # Step 2: Sort by page importance and compute head ranks
    sorted_importance, sorted_head_ranks, _ = prepare_sorted_data(estimated_importance)

    # Step 3: Evaluate all candidates in parallel
    best_candidate = evaluate_candidates_fully_parallel(
        candidates,
        sorted_importance,
        sorted_head_ranks,
        page_size,
    )

    # Step 4: Log coverage comparison for all candidates
    if verbose:
        _log_candidates_comparison(
            candidates, best_candidate, layer_idx, importance_method
        )

    return best_candidate


def _log_candidates_comparison(
    candidates: List[SparseCandidate],
    best_candidate: SparseCandidate,
    layer_idx: int,
    importance_method: Optional[str] = None,
) -> None:
    """
    Log coverage comparison for all evaluated candidates.

    Args:
        candidates: List of all evaluated candidates with coverage values
        best_candidate: The selected best candidate
        layer_idx: Layer index for logging
        importance_method: Importance estimation method used
    """
    if importance_method is None:
        importance_method = IMPORTANCE_METHOD

    method_str = (
        "AttentionWeight" if importance_method == "attention_weight" else "QKScore"
    )
    layer_str = f"Layer {layer_idx}" if layer_idx >= 0 else "Layer ?"

    # For attention_weight: show as percentage (coverage ratio)
    # For qk_score: show as absolute value (score sum)
    is_attention_weight = importance_method == "attention_weight"
    metric_label = "Coverage" if is_attention_weight else "Score"

    # Sort candidates by importance (coverage or score)
    sorted_candidates = sorted(
        candidates,
        key=lambda c: c.estimated_coverage,
        reverse=True,
    )

    # This is a per-update diagnostic table; emit it at DEBUG level so it does
    # not spam stdout in normal runs.
    if not logger.isEnabledFor(logging.DEBUG):
        return

    sep = "─" * 80
    lines = [
        f"[DynamicSparse-{method_str}] {layer_str}: Candidate {metric_label} Comparison",
        sep,
        f"{'Rank':<6} {'Key':>8} {'Critical':>8} {'Head':>8} {metric_label:>14} {'Status':<10}",
        sep,
    ]

    for rank, candidate in enumerate(sorted_candidates, 1):
        is_best = (
            candidate.key_top_count == best_candidate.key_top_count
            and candidate.critical_top_count == best_candidate.critical_top_count
            and candidate.ambient_head_count == best_candidate.ambient_head_count
        )
        status = "* BEST" if is_best else ""

        # Format metric value based on method
        if is_attention_weight:
            metric_value = f"{candidate.estimated_coverage:>13.4%}"
        else:
            metric_value = f"{candidate.estimated_coverage:>14.2f}"

        lines.append(
            f"{rank:<6} {candidate.key_top_count:>8} {candidate.critical_top_count:>8} "
            f"{candidate.ambient_head_count:>8} {metric_value} {status:<10}"
        )

    lines.append(sep)

    # Format final output based on method
    if is_attention_weight:
        metric_str = f"{metric_label.lower()}={best_candidate.estimated_coverage:.4%}"
    else:
        metric_str = f"{metric_label.lower()}={best_candidate.estimated_coverage:.2f}"

    lines.append(
        f"[DynamicSparse-{method_str}] {layer_str}: Selected config - "
        f"key={best_candidate.key_top_count}, critical={best_candidate.critical_top_count}, "
        f"head={best_candidate.ambient_head_count}, {metric_str}"
    )
    logger.debug("\n".join(lines))
