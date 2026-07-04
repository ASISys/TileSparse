import logging
import torch
import triton
import triton.language as tl

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

is_hip_ = current_platform.is_rocm()

logger = logging.getLogger(__name__)


# ===================================================================
# Sparse Attention Helper Functions
# ===================================================================


@triton.jit
def compute_page_digest_kernel(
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
    USE_ROBUST_BOUNDS: tl.constexpr,
):
    """
    Compute min/max digest for each page of K cache.

    Supports PE (Position Encoding):
    - K_Buffer storage format: [main_part (BLOCK_DMODEL), pe_part (BLOCK_DPE)]
    - Computes min/max digest for both main_part and pe_part

    When USE_ROBUST_BOUNDS=True:
        Uses robust strategy: compute bounds based on center and average distance to reduce outlier impact
    When USE_ROBUST_BOUNDS=False:
        Direct use of raw min/max values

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
    # Use float32 for accumulation to maintain precision and avoid type conflicts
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
        # Convert to float32 for accumulation (to match raw_mins/raw_maxs type)
        k_fp32 = k.to(tl.float32)

        # Update min/max for main part
        raw_mins = tl.minimum(raw_mins, k_fp32)
        raw_maxs = tl.maximum(raw_maxs, k_fp32)

        # Load and update PE part if present
        if BLOCK_DPE > 0:
            offs_buf_kpe = kv_loc * stride_buf_kbs + offs_dpe
            kpe = tl.load(
                K_Buffer + offs_buf_kpe,
                mask=mask_dpe,
                other=0.0,
            )
            # Convert to float32 for accumulation
            kpe_fp32 = kpe.to(tl.float32)
            raw_mins_pe = tl.minimum(raw_mins_pe, kpe_fp32)
            raw_maxs_pe = tl.maximum(raw_maxs_pe, kpe_fp32)

    # Choose strategy based on configuration (main part)
    if USE_ROBUST_BOUNDS:
        # Robust strategy: based on center and average distance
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

            # Convert to float32 and accumulate absolute distance from center
            k_fp32 = k.to(tl.float32)
            dists_sum += tl.abs(k_fp32 - centers)

        # Compute average distance
        avg_dists = dists_sum / page_num_tokens

        # Compute robust bounds
        k_mins = centers - avg_dists
        k_maxs = centers + avg_dists
    else:
        # Direct use of raw min/max
        k_mins = raw_mins
        k_maxs = raw_maxs

    # Process PE part (if exists)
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

                # Convert to float32 and accumulate absolute distance from center
                kpe_fp32 = kpe.to(tl.float32)
                dists_sum_pe += tl.abs(kpe_fp32 - centers_pe)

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


@torch.compile(mode="reduce-overhead")
def estimate_page_scores_torch(
    q: torch.Tensor,
    page_mins: torch.Tensor,
    page_maxs: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    """
    Estimate page importance scores using PyTorch einsum.

    This function computes page scores by:
    1. Creating q_pos: setting all negative values in q to 0
    2. Creating q_neg: setting all positive values in q to 0
    3. Computing: page_scores = q_pos @ page_maxs + q_neg @ page_mins
    4. Applying sm_scale

    Args:
        q: Query tensor [batch, num_heads, head_dim]
        page_mins: Page minimum values [batch, max_num_pages, head_dim]
        page_maxs: Page maximum values [batch, max_num_pages, head_dim]
        sm_scale: Attention scaling factor (1/sqrt(head_dim))

    Returns:
        page_scores: [batch, num_heads, max_num_pages]
    """
    # Create q_pos: keep positive values, set negative to 0
    q_pos = torch.where(q > 0, q, torch.zeros_like(q))

    # Create q_neg: keep negative values, set positive to 0
    q_neg = torch.where(q < 0, q, torch.zeros_like(q))

    # Compute page scores using einsum
    # q_pos: [batch, num_heads, head_dim]
    # page_maxs: [batch, max_num_pages, head_dim]
    # Result: [batch, num_heads, max_num_pages]
    scores_from_pos = torch.einsum('bhd,bpd->bhp', q_pos, page_maxs)

    # q_neg: [batch, num_heads, head_dim]
    # page_mins: [batch, max_num_pages, head_dim]
    # Result: [batch, num_heads, max_num_pages]
    scores_from_neg = torch.einsum('bhd,bpd->bhp', q_neg, page_mins)

    # Combine scores and apply scaling
    page_scores = (scores_from_pos + scores_from_neg) * sm_scale

    return page_scores


@torch.compile(mode="reduce-overhead")
def create_page_lists_gpu(
    page_scores: torch.Tensor,
    b_seq_len: torch.Tensor,
    key_top_count: int,
    critical_top_count: int,
    ambient_head_count: int,
    page_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Create page lists for each Q head using vectorized operations (no batch loops).

    This function uses GPU-friendly operations to create page selection lists:
    - Computes estimated importance from page_scores (QK scores)
    - argsort + rank-based selection for variable-length top-k
    - Boolean masks for special pages handling
    - Returns page indices sorted by page ID (not by importance)

    Args:
        page_scores: [batch, num_heads, max_num_pages]
        b_seq_len: [batch]
        key_top_count: Number of key tokens to keep (absolute count, will be converted to pages)
        critical_top_count: Number of critical tokens (absolute count, will be converted to pages)
                        NOTE: This includes special pages (last, second-to-last)
        ambient_head_count: Number of Q heads to keep for non-critical pages (absolute count)
        page_size: Page size for sparsification

    Returns:
        page_lists: [batch, num_heads, max_num_pages] int32 tensor
                    Each entry contains the page ID to process, or -1 for padding
                    Page IDs are sorted in ascending order (not by importance)
        page_counts: [batch, num_heads] int32 tensor
                     Number of valid pages for each (batch, head) pair
    """
    batch, num_heads, max_num_pages = page_scores.shape
    device = page_scores.device

    # Compute number of pages per batch [batch]
    num_pages_per_batch = (b_seq_len + page_size - 1) // page_size

    # Convert token counts to page counts
    num_pages_to_select_from_count = (key_top_count + page_size - 1) // page_size
    num_critical_pages_from_count = (critical_top_count + page_size - 1) // page_size

    # Use page_scores directly as estimated importance (QK score method)
    estimated_importance = page_scores  # [batch, num_heads, max_num_pages]

    # Create validity mask for pages
    page_indices = torch.arange(max_num_pages, device=device).unsqueeze(
        0
    )  # [1, max_num_pages]
    num_pages_expanded = num_pages_per_batch.unsqueeze(1)  # [batch, 1]
    valid_mask = page_indices < num_pages_expanded  # [batch, max_num_pages]

    # Step 1: Compute page importance (sum across all heads) [batch, max_num_pages]
    page_importance = estimated_importance.sum(dim=1)  # [batch, max_num_pages]

    # Step 2: Create special pages mask [batch, max_num_pages]
    # Special pages: last page (num_pages-1), second-to-last page (num_pages-2)
    special_mask = (page_indices == num_pages_expanded - 1) | (
        page_indices == num_pages_expanded - 2
    )
    special_mask = special_mask & valid_mask  # [batch, max_num_pages]

    # Step 3: Select top pages using argsort + rank-based masking
    num_pages_to_select = torch.minimum(
        torch.full_like(num_pages_per_batch, num_pages_to_select_from_count),
        num_pages_per_batch,
    )  # [batch]
    num_pages_to_select = torch.clamp(num_pages_to_select, min=0)  # [batch]

    # Exclude special pages from importance-based selection
    page_importance_for_selection = page_importance.clone()
    page_importance_for_selection[special_mask] = float("-inf")

    # Get ranks using stable argsort (descending order)
    sorted_indices = torch.argsort(
        page_importance_for_selection, dim=1, descending=True, stable=True
    )  # [batch, max_num_pages]
    ranks = torch.argsort(sorted_indices, dim=1, stable=True)  # [batch, max_num_pages]

    # Compute how many non-special pages to select
    num_special_pages = special_mask.sum(dim=1)  # [batch]
    num_remaining_to_select = torch.clamp(
        num_pages_to_select - num_special_pages, min=0
    )  # [batch]

    # Create mask for selected non-special pages
    selected_remaining_mask = ranks < num_remaining_to_select.unsqueeze(
        1
    )  # [batch, max_num_pages]
    selected_remaining_mask = selected_remaining_mask & ~special_mask

    # All selected pages (special + selected remaining)
    all_selected_pages_mask = (
        special_mask | selected_remaining_mask
    )  # [batch, max_num_pages]

    # Step 4: Determine critical pages
    num_critical_pages_total = torch.minimum(
        torch.full_like(num_pages_per_batch, num_critical_pages_from_count),
        num_pages_per_batch,
    )  # [batch]
    num_critical_pages_total = torch.clamp(num_critical_pages_total, min=0)  # [batch]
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
    critical_pages_mask = critical_pages_mask & selected_remaining_mask

    # Combine critical and special pages
    critical_or_special_mask = special_mask | critical_pages_mask  # [batch, max_num_pages]
    non_critical_mask = selected_remaining_mask & ~critical_pages_mask  # [batch, max_num_pages]

    # Step 5: For non-critical pages, select top heads per page
    num_heads_to_select = max(0, min(ambient_head_count, num_heads))

    # Get top heads for each non-critical page [batch, max_num_pages, num_heads]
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

    # Step 7: Convert page mask to page lists sorted by page ID
    # Use vectorized operations to extract page IDs
    page_lists = torch.full(
        (batch, num_heads, max_num_pages), -1, dtype=torch.int32, device=device
    )
    page_counts = page_mask.sum(dim=2).to(torch.int32)  # [batch, num_heads]

    # For each position, compute the page ID if selected, else -1
    # Create page ID tensor [1, 1, max_num_pages]
    page_id_tensor = torch.arange(max_num_pages, device=device).view(1, 1, -1)

    # Where mask is True, use page ID; where False, use max value for sorting
    masked_page_ids = torch.where(
        page_mask,
        page_id_tensor.expand(batch, num_heads, -1),
        torch.full((1,), max_num_pages, dtype=torch.int32, device=device)
    )

    # Sort to bring selected pages to the front (they have smaller IDs than max_num_pages)
    sorted_page_ids, _ = torch.sort(masked_page_ids, dim=2)

    # Replace max_num_pages values with -1 for padding
    page_lists = torch.where(
        sorted_page_ids < max_num_pages,
        sorted_page_ids.to(torch.int32),
        torch.full((1,), -1, dtype=torch.int32, device=device)
    )

    return page_lists, page_counts
