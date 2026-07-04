import logging
import torch
import triton
import triton.language as tl

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

is_hip_ = current_platform.is_rocm()

logger = logging.getLogger(__name__)


# ===================================================================
# Flash Attention Kernels
# ===================================================================


@triton.jit
def tanh(x):
    # Tanh is just a scaled sigmoid
    return 2 * tl.sigmoid(2 * x) - 1


@triton.jit
def sparse_fwd_grouped_kernel_stage1(
    Q,
    K_Buffer,
    V_Buffer,
    Page_Lists,  # NEW: Page lists [batch, num_heads, max_num_pages] int32
    Page_Counts,  # NEW: Page counts [batch, num_heads] int32
    sm_scale,
    Req_to_tokens,
    B_Seqlen,
    Att_Out,
    stride_req_to_tokens_b,
    stride_qbs,
    stride_qh,
    stride_buf_kbs,
    stride_buf_kh,
    stride_buf_vbs,
    stride_buf_vh,
    stride_pagelist_b,  # NEW: Page list strides
    stride_pagelist_h,
    stride_pagelist_p,
    stride_pagecount_b,  # NEW: Page count strides
    stride_pagecount_h,
    stride_mid_ob,
    stride_mid_oh,
    stride_mid_os,
    kv_group_num: tl.constexpr,
    q_head_num: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DPE: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NUM_KV_SPLITS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    logit_cap: tl.constexpr,
    Lk: tl.constexpr,
    Lv: tl.constexpr,
    USE_PAGE_LISTS: tl.constexpr,  # NEW: Whether to use page lists for sparsity
):
    """
    Sparse Flash Attention Stage 1 Kernel (Grouped Query Attention) - Page-based

    This kernel implements sparse Flash Attention with online softmax using page lists:
    - Loads Q once
    - Iterates only over selected pages from Page_Lists (sorted by page ID)
    - Loads K, V blocks only for selected pages
    - Computes online softmax with incremental max and sum updates
    - Accumulates weighted V values

    Args:
        Page_Lists: [batch, num_heads, max_num_pages] int32 tensor with page IDs to process
                    Sorted by page ID (ascending), -1 for padding
        Page_Counts: [batch, num_heads] int32 tensor with number of valid pages per head
        USE_PAGE_LISTS: Compile-time constant to enable page-based sparsity
    """
    cur_batch = tl.program_id(0)
    cur_head_id = tl.program_id(1)
    cur_kv_head = cur_head_id // tl.cdiv(kv_group_num, BLOCK_H)
    split_kv_id = tl.program_id(2)

    if kv_group_num > BLOCK_H:
        VALID_BLOCK_H: tl.constexpr = BLOCK_H
    else:
        VALID_BLOCK_H: tl.constexpr = kv_group_num
    cur_head = cur_head_id * VALID_BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < (cur_head_id + 1) * VALID_BLOCK_H
    mask_h = mask_h & (cur_head < q_head_num)

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lk
    mask_dv = offs_dv < Lv
    cur_batch_seq_len = tl.load(B_Seqlen + cur_batch)
    cur_batch_req_idx = cur_batch

    # Load Q
    offs_q = cur_batch * stride_qbs + cur_head[:, None] * stride_qh + offs_d[None, :]
    q = tl.load(Q + offs_q, mask=(mask_h[:, None]) & (mask_d[None, :]), other=0.0)

    # Load Q position encoding if present
    if BLOCK_DPE > 0:
        offs_dpe = BLOCK_DMODEL + tl.arange(0, BLOCK_DPE)
        mask_dpe = offs_dpe < Lk
        off_qpe = (
            cur_batch * stride_qbs + cur_head[:, None] * stride_qh + offs_dpe[None, :]
        )
        qpe = tl.load(
            Q + off_qpe, mask=(mask_h[:, None]) & (mask_dpe[None, :]), other=0.0
        )

    # Initialize online softmax accumulators
    e_max = tl.zeros([BLOCK_H], dtype=tl.float32) - float("inf")
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, BLOCK_DV], dtype=tl.float32)

    if USE_PAGE_LISTS:
        # Page-based sparse attention: iterate only over selected pages
        # Compute KV split range in terms of tokens
        kv_len_per_split = tl.cdiv(cur_batch_seq_len, NUM_KV_SPLITS)
        split_kv_start = kv_len_per_split * split_kv_id
        split_kv_end = tl.minimum(split_kv_start + kv_len_per_split, cur_batch_seq_len)

        if split_kv_end > split_kv_start:
            # Compute first head index for this block
            first_head_idx = cur_head_id * VALID_BLOCK_H

            # Load page count for first head in block (use as representative)
            page_count = tl.load(
                Page_Counts + cur_batch * stride_pagecount_b + first_head_idx * stride_pagecount_h
            )

            # Iterate over selected pages (already sorted by page ID)
            for page_idx in range(0, page_count):
                # Load page ID for the first head
                page_id = tl.load(
                    Page_Lists
                    + cur_batch * stride_pagelist_b
                    + first_head_idx * stride_pagelist_h
                    + page_idx * stride_pagelist_p,
                    mask=True,
                    other=-1
                )

                if page_id >= 0:
                    # Compute token range for this page
                    page_start_token = page_id * PAGE_SIZE
                    page_end_token = tl.minimum(page_start_token + PAGE_SIZE, cur_batch_seq_len)

                    # Check if this page overlaps with current KV split
                    page_overlaps_split = (page_end_token > split_kv_start) and (page_start_token < split_kv_end)

                    if page_overlaps_split:
                        # Compute overlap range
                        actual_start = tl.maximum(page_start_token, split_kv_start)
                        actual_end = tl.minimum(page_end_token, split_kv_end)

                        # Process tokens in this page range in blocks of BLOCK_N
                        for start_n in range(actual_start, actual_end, BLOCK_N):
                            offs_n = start_n + tl.arange(0, BLOCK_N)

                            # Get page numbers and locations
                            kv_page_number = tl.load(
                                Req_to_tokens
                                + stride_req_to_tokens_b * cur_batch_req_idx
                                + offs_n // PAGE_SIZE,
                                mask=offs_n < actual_end,
                                other=0,
                            )
                            kv_loc = kv_page_number * PAGE_SIZE + offs_n % PAGE_SIZE

                            # Load K
                            offs_buf_k = (
                                kv_loc[None, :] * stride_buf_kbs
                                + cur_kv_head * stride_buf_kh
                                + offs_d[:, None]
                            )
                            k = tl.load(
                                K_Buffer + offs_buf_k,
                                mask=(offs_n[None, :] < actual_end) & (mask_d[:, None]),
                                other=0.0,
                            )

                            # Compute QK
                            qk = tl.dot(q, k.to(q.dtype))

                            # Add position encoding contribution if present
                            if BLOCK_DPE > 0:
                                offs_buf_kpe = (
                                    kv_loc[None, :] * stride_buf_kbs
                                    + cur_kv_head * stride_buf_kh
                                    + offs_dpe[:, None]
                                )
                                kpe = tl.load(
                                    K_Buffer + offs_buf_kpe,
                                    mask=(offs_n[None, :] < actual_end) & (mask_dpe[:, None]),
                                    other=0.0,
                                )
                                qk += tl.dot(qpe, kpe.to(qpe.dtype))

                            # Apply scaling
                            qk *= sm_scale

                            # Apply logit capping if specified
                            if logit_cap > 0:
                                qk = logit_cap * tanh(qk / logit_cap)

                            # Apply sequence length mask (always needed)
                            qk = tl.where(
                                mask_h[:, None] & (offs_n[None, :] < actual_end), qk, float("-inf")
                            )

                            # Load V
                            offs_buf_v = (
                                kv_loc[:, None] * stride_buf_vbs
                                + cur_kv_head * stride_buf_vh
                                + offs_dv[None, :]
                            )
                            v = tl.load(
                                V_Buffer + offs_buf_v,
                                mask=(offs_n[:, None] < actual_end) & (mask_dv[None, :]),
                                other=0.0,
                            )

                            # Online softmax update
                            n_e_max = tl.maximum(tl.max(qk, 1), e_max)
                            re_scale = tl.exp(e_max - n_e_max)
                            p = tl.exp(qk - n_e_max[:, None])

                            # Update accumulator with rescaling
                            acc *= re_scale[:, None]
                            acc += tl.dot(p.to(v.dtype), v)

                            # Update sum with rescaling
                            e_sum = e_sum * re_scale + tl.sum(p, 1)
                            e_max = n_e_max
    else:
        # Dense attention: iterate over all tokens
        # Compute KV split range
        kv_len_per_split = tl.cdiv(cur_batch_seq_len, NUM_KV_SPLITS)
        split_kv_start = kv_len_per_split * split_kv_id
        split_kv_end = tl.minimum(split_kv_start + kv_len_per_split, cur_batch_seq_len)

        if split_kv_end > split_kv_start:
            # Iterate over KV blocks
            for start_n in range(split_kv_start, split_kv_end, BLOCK_N):
                offs_n = start_n + tl.arange(0, BLOCK_N)

                # Get page numbers and locations
                kv_page_number = tl.load(
                    Req_to_tokens
                    + stride_req_to_tokens_b * cur_batch_req_idx
                    + offs_n // PAGE_SIZE,
                    mask=offs_n < split_kv_end,
                    other=0,
                )
                kv_loc = kv_page_number * PAGE_SIZE + offs_n % PAGE_SIZE

                # Load K
                offs_buf_k = (
                    kv_loc[None, :] * stride_buf_kbs
                    + cur_kv_head * stride_buf_kh
                    + offs_d[:, None]
                )
                k = tl.load(
                    K_Buffer + offs_buf_k,
                    mask=(offs_n[None, :] < split_kv_end) & (mask_d[:, None]),
                    other=0.0,
                )

                # Compute QK
                qk = tl.dot(q, k.to(q.dtype))

                # Add position encoding contribution if present
                if BLOCK_DPE > 0:
                    offs_buf_kpe = (
                        kv_loc[None, :] * stride_buf_kbs
                        + cur_kv_head * stride_buf_kh
                        + offs_dpe[:, None]
                    )
                    kpe = tl.load(
                        K_Buffer + offs_buf_kpe,
                        mask=(offs_n[None, :] < split_kv_end) & (mask_dpe[:, None]),
                        other=0.0,
                    )
                    qk += tl.dot(qpe, kpe.to(qpe.dtype))

                # Apply scaling
                qk *= sm_scale

                # Apply logit capping if specified
                if logit_cap > 0:
                    qk = logit_cap * tanh(qk / logit_cap)

                # Apply sequence length mask (always needed)
                qk = tl.where(
                    mask_h[:, None] & (offs_n[None, :] < split_kv_end), qk, float("-inf")
                )

                # Load V
                offs_buf_v = (
                    kv_loc[:, None] * stride_buf_vbs
                    + cur_kv_head * stride_buf_vh
                    + offs_dv[None, :]
                )
                v = tl.load(
                    V_Buffer + offs_buf_v,
                    mask=(offs_n[:, None] < split_kv_end) & (mask_dv[None, :]),
                    other=0.0,
                )

                # Online softmax update
                n_e_max = tl.maximum(tl.max(qk, 1), e_max)
                re_scale = tl.exp(e_max - n_e_max)
                p = tl.exp(qk - n_e_max[:, None])

                # Update accumulator with rescaling
                acc *= re_scale[:, None]
                acc += tl.dot(p.to(v.dtype), v)

                # Update sum with rescaling
                e_sum = e_sum * re_scale + tl.sum(p, 1)
                e_max = n_e_max

    # Store intermediate results
    offs_mid_o = (
        cur_batch * stride_mid_ob
        + cur_head[:, None] * stride_mid_oh
        + split_kv_id * stride_mid_os
        + offs_dv[None, :]
    )

    tl.store(
        Att_Out + offs_mid_o,
        acc / e_sum[:, None],
        mask=(mask_h[:, None]) & (mask_dv[None, :]),
    )

    # Store log-sum-exp
    offs_mid_o_1 = (
        cur_batch * stride_mid_ob
        + cur_head * stride_mid_oh
        + split_kv_id * stride_mid_os
        + Lv
    )

    tl.store(
        Att_Out + offs_mid_o_1,
        e_max + tl.log(e_sum),
        mask=mask_h,
    )


def sparse_decode_grouped_att_m_fwd(
    q,
    k_buffer,
    v_buffer,
    att_out,
    Req_to_tokens,
    B_Seqlen,
    num_kv_splits,
    sm_scale,
    page_size,
    logit_cap,
    page_lists=None,
    page_counts=None,
):
    """
    Sparse Flash Attention Stage 1 (forward pass with optional page lists)

    Args:
        page_lists: Optional [batch, num_heads, max_num_pages] int32 tensor with page IDs (sorted)
        page_counts: Optional [batch, num_heads] int32 tensor with number of valid pages per head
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

    BLOCK_H = 16
    NUM_KV_SPLITS = num_kv_splits
    grid = (
        batch,
        triton.cdiv(head_num, min(BLOCK_H, kv_group_num)),
        NUM_KV_SPLITS,
    )

    extra_kargs = {}
    num_stages = 2
    if is_hip_:
        extra_kargs = {"waves_per_eu": 1, "matrix_instr_nonkdim": 16, "kpack": 2}
        num_stages = 1

    # Determine if we need to use page lists for sparsity
    USE_PAGE_LISTS = page_lists is not None and page_counts is not None

    # Create dummy tensors if not provided (for kernel interface)
    if not USE_PAGE_LISTS:
        # Compute max_seq_len from B_Seqlen (causes CUDA sync)
        max_seq_len = int(torch.max(B_Seqlen).item())
        max_num_pages = (max_seq_len + page_size - 1) // page_size

        # Create dummy tensors with correct shape but won't be used
        page_lists = torch.zeros(
            (batch, head_num, max_num_pages),
            dtype=torch.int32,
            device=q.device,
        )
        page_counts = torch.zeros(
            (batch, head_num),
            dtype=torch.int32,
            device=q.device,
        )

    stride_pagelist_b = page_lists.stride(0)
    stride_pagelist_h = page_lists.stride(1)
    stride_pagelist_p = page_lists.stride(2) if page_lists.ndim > 2 else 0
    stride_pagecount_b = page_counts.stride(0)
    stride_pagecount_h = page_counts.stride(1) if page_counts.ndim > 1 else 0

    sparse_fwd_grouped_kernel_stage1[grid](
        q,
        k_buffer,
        v_buffer,
        page_lists,
        page_counts,
        sm_scale,
        Req_to_tokens,
        B_Seqlen,
        att_out,
        Req_to_tokens.stride(0),
        q.stride(0),
        q.stride(1),
        k_buffer.stride(-3),
        k_buffer.stride(-2),
        v_buffer.stride(-3),
        v_buffer.stride(-2),
        stride_pagelist_b,
        stride_pagelist_h,
        stride_pagelist_p,
        stride_pagecount_b,
        stride_pagecount_h,
        att_out.stride(0),
        att_out.stride(1),
        att_out.stride(2),
        kv_group_num=kv_group_num,
        q_head_num=head_num,
        BLOCK_DMODEL=BLOCK_DMODEL,
        BLOCK_DPE=BLOCK_DPE,
        BLOCK_DV=BLOCK_DV,
        BLOCK_N=BLOCK,
        BLOCK_H=BLOCK_H,
        NUM_KV_SPLITS=NUM_KV_SPLITS,
        PAGE_SIZE=page_size,
        logit_cap=logit_cap,
        Lk=Lk,
        Lv=Lv,
        USE_PAGE_LISTS=USE_PAGE_LISTS,
        num_warps=4,
        num_stages=num_stages,
        **extra_kargs,
    )


@triton.jit
def fwd_kernel_stage2(
    Mid_O,
    o,
    lse,
    B_Seqlen,
    stride_mid_ob,
    stride_mid_oh,
    stride_mid_os,
    stride_obs,
    stride_oh,
    stride_lse_bs,
    NUM_KV_SPLITS: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    Lv: tl.constexpr,
):
    """
    Flash Attention Stage 2 Kernel (same as dense version)

    Combines results from multiple KV splits using online softmax reduction.
    """
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)

    cur_batch_seq_len = tl.load(B_Seqlen + cur_batch)

    offs_d = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lv

    e_sum = 0.0
    e_max = -float("inf")
    acc = tl.zeros([BLOCK_DV], dtype=tl.float32)

    offs_v = cur_batch * stride_mid_ob + cur_head * stride_mid_oh + offs_d
    offs_logic = cur_batch * stride_mid_ob + cur_head * stride_mid_oh + Lv

    for split_kv_id in range(0, NUM_KV_SPLITS):
        kv_len_per_split = tl.cdiv(cur_batch_seq_len, NUM_KV_SPLITS)
        split_kv_start = kv_len_per_split * split_kv_id
        split_kv_end = tl.minimum(split_kv_start + kv_len_per_split, cur_batch_seq_len)

        if split_kv_end > split_kv_start:
            tv = tl.load(
                Mid_O + offs_v + split_kv_id * stride_mid_os, mask=mask_d, other=0.0
            )
            tlogic = tl.load(Mid_O + offs_logic + split_kv_id * stride_mid_os)
            n_e_max = tl.maximum(tlogic, e_max)

            old_scale = tl.exp(e_max - n_e_max)
            acc *= old_scale
            exp_logic = tl.exp(tlogic - n_e_max)
            acc += exp_logic * tv

            e_sum = e_sum * old_scale + exp_logic
            e_max = n_e_max

    tl.store(
        o + cur_batch * stride_obs + cur_head * stride_oh + offs_d,
        acc / e_sum,
        mask=mask_d,
    )
    lse_val = e_max + tl.log(e_sum)
    tl.store(
        lse + cur_batch * stride_lse_bs + cur_head,
        lse_val,
    )


def decode_softmax_reducev_fwd(
    logits,
    q,
    o,
    lse,
    v_buffer,
    b_seq_len,
    num_kv_splits,
):
    """
    Flash Attention Stage 2 (same as dense version)

    Reduces intermediate results from multiple KV splits.
    """
    batch, head_num = q.shape[0], q.shape[1]
    Lv = v_buffer.shape[-1]
    BLOCK_DV = triton.next_power_of_2(Lv)

    NUM_KV_SPLITS = num_kv_splits

    extra_kargs = {}
    if is_hip_:
        extra_kargs = {"waves_per_eu": 4, "matrix_instr_nonkdim": 16, "kpack": 2}

    grid = (batch, head_num)
    fwd_kernel_stage2[grid](
        logits,
        o,
        lse,
        b_seq_len,
        logits.stride(0),
        logits.stride(1),
        logits.stride(2),
        o.stride(0),
        o.stride(1),
        lse.stride(0),
        NUM_KV_SPLITS=NUM_KV_SPLITS,
        BLOCK_DV=BLOCK_DV,
        Lv=Lv,
        num_warps=4,
        num_stages=2,
        **extra_kargs,
    )
