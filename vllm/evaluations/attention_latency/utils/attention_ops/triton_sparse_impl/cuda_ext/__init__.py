# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
CUDA extension for create_page_lists_gpu.

Drop-in replacement for the PyTorch torch.compile version in pre_attn.py.
Provides a single fused CUDA kernel for A100 with MLA (128 Q heads).

Usage:
    from .cuda_ext import create_page_lists_gpu
"""

import os
import sys
import torch

# Ensure the directory containing the pre-built .so is on sys.path
_dir = os.path.dirname(os.path.abspath(__file__))
if _dir not in sys.path:
    sys.path.insert(0, _dir)

# Try to import pre-built extension first
try:
    import create_page_lists_ext as _ext
except ImportError:
    # JIT compile as fallback
    from torch.utils.cpp_extension import load

    _dir = os.path.dirname(os.path.abspath(__file__))
    _ext = load(
        name="create_page_lists_ext",
        sources=[
            os.path.join(_dir, "create_page_lists.cu"),
            os.path.join(_dir, "bindings.cpp"),
        ],
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            "-gencode", "arch=compute_80,code=sm_80",
            "-std=c++17",
            "--expt-relaxed-constexpr",
        ],
        extra_cflags=["-O3", "-std=c++17"],
        build_directory=os.path.join(_dir, "_build"),
        verbose=False,
    )


def create_page_lists_gpu(
    page_scores: torch.Tensor,
    b_seq_len: torch.Tensor,
    key_top_count: int,
    critical_top_count: int,
    ambient_head_count: int,
    page_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Create page lists for each Q head — CUDA fused kernel version.

    Drop-in replacement for the torch.compile version in pre_attn.py.
    Identical signature, identical output.

    Args:
        page_scores: [batch, num_heads, max_num_pages] float32
        b_seq_len: [batch] int32 or int64
        key_top_count: Number of key tokens to keep (absolute count)
        critical_top_count: Number of critical tokens (absolute count)
        ambient_head_count: Number of Q heads to keep for non-critical pages
        page_size: Page size for sparsification

    Returns:
        page_lists: [batch, num_heads, max_num_pages] int32
        page_counts: [batch, num_heads] int32
    """
    page_scores_f32 = page_scores.float().contiguous()

    results = _ext.create_page_lists(
        page_scores_f32,
        b_seq_len,
        int(key_top_count),
        int(critical_top_count),
        int(ambient_head_count),
        int(page_size),
    )
    return results[0], results[1]
