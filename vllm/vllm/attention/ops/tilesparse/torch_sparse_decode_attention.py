"""
Attention Sparsification Module

This module provides page-based sparsification strategies for attention computation.
It decides which Q heads and K tokens to compute attention for, and returns
a mask that can be applied to attention scores.

Key Features:
- Page-based sparsification with configurable page size
- Min/Max representative vectors for efficient page-query correlation estimation
- Parameterized sparsification ratios via environment variables
- Special handling for first and last pages (always selected)
- Critical token support (some pages use all Q heads)

Sparsification Strategy:
-----------------------
1. Tokens are divided into pages of consecutive tokens (default: 16 tokens per page)
2. Each page computes min/max representative vectors for keys
3. Page selection: Estimate page-query correlation using min/max bounds
   - Compute upper bound of attention scores for each page
   - Sum scores across all Q heads to get page importance
   - Select top KEY_TOP_RATIO pages based on importance
4. Q Head sparsification: For non-critical pages
   - CRITICAL_TOP_RATIO of pages use all Q heads (highest importance pages)
   - Remaining pages only use HEAD_TOP_RATIO of Q heads (per-page top heads)
5. Special pages: First page and last two pages are always fully selected

Environment Variables:
---------------------
- HEAD_TOP_RATIO: Percentage of Q heads to keep for non-critical pages (default: 1.0)
- KEY_TOP_RATIO: Percentage of pages to keep (default: 1.0)
- CRITICAL_TOP_RATIO: Percentage of selected pages that use all Q heads (default: 1.0)
- SPARSIFICATION_PAGE_SIZE: Number of tokens per page (default: 16)

Integration with simplified_attention.py:
-----------------------------------------
The mask is created in STEP 0 (before Q·K^T computation) and applied after
scaling but before softmax. This ensures:
1. Sparsification decisions are made based on Q and K tensors
2. Masked positions become -inf in scores
3. After softmax, masked positions become 0 (no contribution to output)
"""

import os
import torch
from typing import Tuple


def get_sparsification_config() -> Tuple[float, float, float, int]:
    """
    Get sparsification configuration from environment variables.

    Returns:
        Tuple of (key_top_ratio, critical_top_ratio, head_top_ratio, page_size)
    """
    key_top_ratio = float(os.environ.get("KEY_TOP_RATIO", "1.0"))
    critical_top_ratio = float(os.environ.get("CRITICAL_TOP_RATIO", "1.0"))
    head_top_ratio = float(os.environ.get("HEAD_TOP_RATIO", "1.0"))
    page_size = int(os.environ.get("SPARSIFICATION_PAGE_SIZE", "16"))

    # Validate ratios
    assert 0.0 <= head_top_ratio <= 1.0, f"HEAD_TOP_RATIO must be in [0, 1], got {head_top_ratio}"
    assert 0.0 <= key_top_ratio <= 1.0, f"KEY_TOP_RATIO must be in [0, 1], got {key_top_ratio}"
    assert 0.0 <= critical_top_ratio <= 1.0, f"CRITICAL_TOP_RATIO must be in [0, 1], got {critical_top_ratio}"
    assert page_size > 0, f"PAGE_SIZE must be positive, got {page_size}"

    return key_top_ratio, critical_top_ratio, head_top_ratio, page_size


def compute_page_min_max(
    k_nope: torch.Tensor,  # [seq_len, 1, kv_lora_rank]
    k_pe: torch.Tensor,    # [seq_len, 1, pe_dim]
    sparsification_page_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute min and max representative vectors for each page of keys.

    This function divides the key sequence into pages and computes robust
    min/max bounds using center points and average distances to avoid
    the extreme influence of outliers.

    Method:
    1. Compute raw min/max for each page
    2. Calculate center point: (max + min) / 2
    3. Calculate average distance from center: mean(|center - keys|)
    4. Set bounds: max = center + dist, min = center - dist

    This approach is more robust to outliers than using raw min/max values.

    Args:
        k_nope: Key tensor (main part) [seq_len, 1, kv_lora_rank]
        k_pe: Key tensor (PE part) [seq_len, 1, pe_dim]
        sparsification_page_size: Number of tokens per sparsification page

    Returns:
        Tuple of (k_mins, k_maxs):
            - k_mins: [num_pages, head_dim] - robust minimum bounds per dimension per page
            - k_maxs: [num_pages, head_dim] - robust maximum bounds per dimension per page
    """
    seq_len, _, kv_lora_rank = k_nope.shape
    pe_dim = k_pe.shape[-1]
    head_dim = kv_lora_rank + pe_dim

    k_nope_seq = k_nope.squeeze(1)  # [seq_len, kv_lora_rank]
    k_pe_seq = k_pe.squeeze(1) if pe_dim > 0 else torch.zeros(seq_len, 0, dtype=k_nope.dtype, device=k_nope.device)

    # Concatenate nope and pe parts
    k_full = torch.cat([k_nope_seq, k_pe_seq], dim=-1)  # [seq_len, head_dim]

    # Calculate number of sparsification pages
    num_pages = (seq_len + sparsification_page_size - 1) // sparsification_page_size

    # Pad sequence to be divisible by sparsification_page_size
    padded_len = num_pages * sparsification_page_size
    if padded_len > seq_len:
        padding = torch.zeros(padded_len - seq_len, head_dim, dtype=k_full.dtype, device=k_full.device)
        k_full = torch.cat([k_full, padding], dim=0)

    # Reshape into pages: [num_pages, sparsification_page_size, head_dim]
    k_pages = k_full.view(num_pages, sparsification_page_size, head_dim)

    # Step 1: Compute raw min and max for each page along the sparsification_page_size dimension
    raw_maxs = k_pages.max(dim=1)[0]  # [num_pages, head_dim]
    raw_mins = k_pages.min(dim=1)[0]  # [num_pages, head_dim]

    # Step 2: Calculate center point
    centers = (raw_maxs + raw_mins) / 2  # [num_pages, head_dim]

    # Step 3: Calculate average distance from center
    # Expand centers to match k_pages shape for broadcasting
    centers_expanded = centers.unsqueeze(1)  # [num_pages, 1, head_dim]
    dists = (centers_expanded - k_pages).abs().mean(dim=1)  # [num_pages, head_dim]

    # Step 4: Set robust bounds based on center and average distance
    k_maxs = centers + dists  # [num_pages, head_dim]
    k_mins = centers - dists  # [num_pages, head_dim]

    return k_mins, k_maxs


def estimate_page_scores(
    q_nope: torch.Tensor,  # [head_num, kv_lora_rank]
    q_pe: torch.Tensor,    # [head_num, pe_dim]
    k_mins: torch.Tensor,  # [num_pages, head_dim]
    k_maxs: torch.Tensor,  # [num_pages, head_dim]
) -> torch.Tensor:
    """
    Estimate upper bound of attention scores for each page using min/max bounds.

    For each query and page, we compute the maximum possible dot product
    by choosing either min or max value for each dimension based on query sign.

    Args:
        q_nope: Query tensor (main part) [head_num, kv_lora_rank]
        q_pe: Query tensor (PE part) [head_num, pe_dim]
        k_mins: Page minimum vectors [num_pages, head_dim]
        k_maxs: Page maximum vectors [num_pages, head_dim]

    Returns:
        Page scores [head_num, num_pages] - upper bound of attention scores
    """
    head_num, kv_lora_rank = q_nope.shape
    pe_dim = q_pe.shape[-1]
    num_pages = k_mins.shape[0]

    # Concatenate query parts
    q_full = torch.cat([q_nope, q_pe], dim=-1)  # [head_num, head_dim]

    # For each dimension, choose min or max based on query sign to maximize dot product
    # If q[d] > 0, choose k_max[d]; if q[d] < 0, choose k_min[d]
    # This gives upper bound: max_k(q · k) for k in page

    # Expand dimensions for broadcasting
    q_expanded = q_full.unsqueeze(1)  # [head_num, 1, head_dim]
    k_mins_expanded = k_mins.unsqueeze(0)  # [1, num_pages, head_dim]
    k_maxs_expanded = k_maxs.unsqueeze(0)  # [1, num_pages, head_dim]

    # Choose min or max based on query sign
    k_selected = torch.where(q_expanded > 0, k_maxs_expanded, k_mins_expanded)

    # Compute dot product: [head_num, num_pages]
    page_scores = (q_expanded * k_selected).sum(dim=-1)

    return page_scores


def create_sparsification_mask(
    q_nope: torch.Tensor,  # [head_num, kv_lora_rank]
    q_pe: torch.Tensor,    # [head_num, pe_dim]
    k_nope: torch.Tensor,  # [seq_len, 1, kv_lora_rank]
    k_pe: torch.Tensor,    # [seq_len, 1, pe_dim]
) -> torch.Tensor | None:
    """
    Create a page-based sparsification mask for attention computation.

    This function implements a sophisticated sparsification strategy:
    1. Divide tokens into pages
    2. Compute min/max representative vectors for each page
    3. Estimate page importance using upper bound of attention scores
    4. Select top KEY_TOP_RATIO pages
    5. For non-critical pages, only keep HEAD_TOP_RATIO of Q heads
    6. Always select first page and last two pages

    Args:
        q_nope: Query tensor (main part) [head_num, kv_lora_rank]
        q_pe: Query tensor (PE part) [head_num, pe_dim]
        k_nope: Key tensor (main part) [seq_len, 1, kv_lora_rank]
        k_pe: Key tensor (PE part) [seq_len, 1, pe_dim]

    Returns:
        torch.Tensor: Mask tensor [head_num, seq_len]
            - Values are 0.0 for selected positions (no masking)
            - Values are -inf for masked positions (will become 0 after softmax)
    """
    head_num, kv_lora_rank = q_nope.shape
    seq_len = k_nope.shape[0]

    # Get configuration
    key_top_ratio, critical_top_ratio, head_top_ratio, sparsification_page_size = (
        get_sparsification_config()
    )

    # If all ratios are 1.0, return None (no sparsification)
    if head_top_ratio >= 1.0 and key_top_ratio >= 1.0:
        return None

    # Compute page min/max vectors
    k_mins, k_maxs = compute_page_min_max(k_nope, k_pe, sparsification_page_size)
    num_pages = k_mins.shape[0]

    # Estimate page scores (upper bound of attention)
    page_scores = estimate_page_scores(q_nope, q_pe, k_mins, k_maxs)  # [head_num, num_pages]

    # Sum scores across all Q heads to get page importance
    page_importance = page_scores.sum(dim=0)  # [num_pages]

    # Initialize mask with -inf (all masked)
    mask = torch.full(
        (head_num, seq_len),
        float('-inf'),
        dtype=q_nope.dtype,
        device=q_nope.device
    )

    # Pre-compute number of heads to select for non-critical pages
    num_heads_to_select = max(1, round(head_num * head_top_ratio))

    # Determine which pages to select
    num_pages_to_select = max(1, round(num_pages * key_top_ratio))

    num_critical_pages = max(1, round(num_pages * critical_top_ratio))

    # Always include first page and last two pages
    special_pages = set([0])  # First page
    if num_pages >= 2:
        special_pages.add(num_pages - 1)  # Last page
    if num_pages >= 3:
        special_pages.add(num_pages - 2)  # Second to last page

    # Select top pages based on importance (excluding special pages for now)
    remaining_pages = [i for i in range(num_pages) if i not in special_pages]
    if remaining_pages:
        remaining_importance = page_importance[remaining_pages]
        num_remaining_pages_to_select = max(0, num_pages_to_select - len(special_pages))
        if num_remaining_pages_to_select > 0:
            num_remaining_pages_to_select = min(num_remaining_pages_to_select, len(remaining_pages))
            _, top_indices = torch.topk(remaining_importance, num_remaining_pages_to_select)
            selected_remaining = [remaining_pages[i] for i in top_indices.cpu().tolist()]
        else:
            selected_remaining = []
    else:
        selected_remaining = []

    # Determine critical pages (use all Q heads)
    # Critical pages are the top importance pages among selected remaining pages
    num_remaining_critical_pages = min(num_critical_pages - len(special_pages), len(selected_remaining))
    num_remaining_critical_pages = max(0, num_remaining_critical_pages)
    _, critical_indices = torch.topk(page_importance[selected_remaining], num_remaining_critical_pages)
    critical_pages = set([selected_remaining[i] for i in critical_indices.cpu().tolist()])

    # Separate pages into three categories
    critical_or_special_pages = list(critical_pages) + list(special_pages)
    non_critical_pages = [p for p in selected_remaining if p not in critical_pages]

    # Optimized vectorized mask application
    # Step 1: For all non-critical pages, select top Q heads
    if non_critical_pages:
        # Get top heads for each non-critical page
        non_critical_page_scores = page_scores[:, non_critical_pages]  # [head_num, num_non_critical_pages]
        _, top_head_indices_per_page = torch.topk(non_critical_page_scores, num_heads_to_select, dim=0)  # [num_heads_to_select, num_non_critical_pages]

        # Apply mask for each non-critical page
        for i, page_idx in enumerate(non_critical_pages):
            start_token = page_idx * sparsification_page_size
            end_token = min(start_token + sparsification_page_size, seq_len)
            top_heads = top_head_indices_per_page[:, i]  # [num_heads_to_select]
            mask[top_heads, start_token:end_token] = 0.0

    # Step 2: For critical and special pages, unmask all Q heads
    for page_idx in critical_or_special_pages:
        start_token = page_idx * sparsification_page_size
        end_token = min(start_token + sparsification_page_size, seq_len)
        mask[:, start_token:end_token] = 0.0

    # Step 3: Unselected pages remain -inf (already initialized)

    return mask

def full_test():

    # Create sample tensors
    head_num = 8
    kv_lora_rank = 512
    pe_dim = 64
    seq_len = 2500
    print("=" * 80)
    print("Attention Sparsification Module Test")
    print("=" * 80)

    # Test 1: No sparsification (default)
    print("\nTest 1: No sparsification (all ratios = 1.0)")
    print("-" * 80)
    os.environ["HEAD_TOP_RATIO"] = "1.0"
    os.environ["KEY_TOP_RATIO"] = "1.0"
    os.environ["CRITICAL_TOP_RATIO"] = "1.0"
    os.environ["SPARSIFICATION_PAGE_SIZE"] = "16"

    q_nope = torch.randn(head_num, kv_lora_rank)
    q_pe = torch.randn(head_num, pe_dim)
    k_nope = torch.randn(seq_len, 1, kv_lora_rank)
    k_pe = torch.randn(seq_len, 1, pe_dim)

    mask = create_sparsification_mask(q_nope, q_pe, k_nope, k_pe)

    if mask is None:
        print("No sparsification (mask is None)")
    else:
        print(f"Mask shape: {mask.shape}")
        print(f"Mask min: {mask.min()}, max: {mask.max()}")
        print(f"All zeros (no sparsification): {torch.all(mask == 0)}")

    # Test 2: With sparsification
    print("\nTest 2: With sparsification (KEY=0.5, HEAD=0.5, CRITICAL=0.5)")
    print("-" * 80)
    os.environ["HEAD_TOP_RATIO"] = "0.5"
    os.environ["KEY_TOP_RATIO"] = "0.5"
    os.environ["CRITICAL_TOP_RATIO"] = "0.5"

    mask = create_sparsification_mask(q_nope, q_pe, k_nope, k_pe)

    if mask is None:
        print("No sparsification (mask is None)")
    else:
        print(f"Mask shape: {mask.shape}")
        num_selected = (mask == 0).sum().item()
        total_elements = mask.numel()
        sparsity = 1.0 - (num_selected / total_elements)
        print(f"Selected positions: {num_selected} / {total_elements}")
        print(f"Sparsity: {sparsity * 100:.2f}%")

    # Test 3: Apply mask to scores
    print("\nTest 3: Applying mask to attention scores")
    print("-" * 80)
    scores = torch.randn(head_num, seq_len)
    assert mask is not None
    masked_scores = scores + mask[:, :seq_len]

    print(f"Original scores shape: {scores.shape}")
    print(f"Masked scores shape: {masked_scores.shape}")
    print(f"Number of -inf values: {torch.isinf(masked_scores).sum().item()}")
    print(f"Number of finite values: {torch.isfinite(masked_scores).sum().item()}")

    # Test 4: Aggressive sparsification
    print("\nTest 4: Aggressive sparsification (KEY=0.25, HEAD=0.25, CRITICAL=0.2)")
    print("-" * 80)
    os.environ["HEAD_TOP_RATIO"] = "0.25"
    os.environ["KEY_TOP_RATIO"] = "0.25"
    os.environ["CRITICAL_TOP_RATIO"] = "0.2"

    mask = create_sparsification_mask(q_nope, q_pe, k_nope, k_pe)
    num_selected = (mask == 0).sum().item()
    sparsity = 1.0 - (num_selected / total_elements)
    print(f"Selected positions: {num_selected} / {total_elements}")
    print(f"Sparsity: {sparsity * 100:.2f}%")

    print("\n" + "=" * 80)
    print("All tests completed successfully!")
    print("=" * 80)


def mini_test():
    # Create sample tensors
    head_num = 8
    kv_lora_rank = 512
    pe_dim = 64
    seq_len = 1600

    q_nope = torch.randn(head_num, kv_lora_rank)
    q_pe = torch.randn(head_num, pe_dim)
    k_nope = torch.randn(seq_len, 1, kv_lora_rank)
    k_pe = torch.randn(seq_len, 1, pe_dim)

    total_elements = head_num * seq_len
    
    print("\nTest 4: Aggressive sparsification (KEY=0.25, HEAD=0.25, CRITICAL=0.2)")
    print("-" * 80)
    os.environ["HEAD_TOP_RATIO"] = "0.25"
    os.environ["KEY_TOP_RATIO"] = "0.25"
    os.environ["CRITICAL_TOP_RATIO"] = "0.2"
    os.environ["SPARSIFICATION_PAGE_SIZE"] = "16"

    mask = create_sparsification_mask(q_nope, q_pe, k_nope, k_pe)
    num_selected = (mask == 0).sum().item()
    sparsity = 1.0 - (num_selected / total_elements)
    print(f"Selected positions: {num_selected} / {total_elements}")
    print(f"Sparsity: {sparsity * 100:.2f}%")

if __name__ == "__main__":
    full_test()
