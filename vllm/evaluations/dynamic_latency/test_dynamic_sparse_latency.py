# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Dynamic Sparse Latency Test

This script tests the latency of generate_candidates and evaluate_candidates
functions with specific configurations.
"""

import torch
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from vllm.attention.ops.tilesparse.autotuner import (
    evaluate_candidates,
    generate_candidates,
)
from vllm.attention.ops.tilesparse.sparse_config import SparseConfig


# ============================================================================
# Configuration
# ============================================================================

# Model configuration
TOTAL_HEAD_COUNT = 128
CANDIDATE_HEAD_COUNTS = [80, 96, 112]

# Token budget configuration
TOKEN_BUDGET = 469
CANDIDATE_CRITICAL_RATIOS = [0.125, 0.25, 0.375, 0.5, 0.75, 1.0]  # 12.5%, 25%, 37.5%, 50%, 75%, 100%

# Batch configuration
BATCH_SIZE = 10
SEQ_LEN_PER_REQUEST = 9371
PAGE_SIZE = 32

# Benchmark configuration
NUM_WARMUP_ITERATIONS = 10
NUM_BENCHMARK_ITERATIONS = 100

# Device configuration
DEVICE = "cuda"
DTYPE = torch.float16


# ============================================================================
# Helper Functions
# ============================================================================

def compute_critical_top_counts(token_budget: int, critical_ratios: list) -> list:
    """
    Compute critical_top_count values from critical ratios.

    Args:
        token_budget: Total token budget
        critical_ratios: List of critical ratios (0.0 to 1.0)

    Returns:
        List of critical_top_count values
    """
    return [int(token_budget * ratio) for ratio in critical_ratios]


def create_synthetic_page_scores(
    batch: int,
    num_heads: int,
    seq_len: int,
    page_size: int,
    device: str,
    dtype: torch.dtype,
) -> tuple:
    """
    Create synthetic page scores for benchmarking.

    Args:
        batch: Batch size
        num_heads: Number of query heads
        seq_len: Sequence length per request
        page_size: Page size for computing number of pages
        device: Device to create tensors on
        dtype: Data type for tensors

    Returns:
        Tuple of (page_scores, b_seq_len)
    """
    max_num_pages = (seq_len + page_size - 1) // page_size

    # Create random page scores
    page_scores = torch.randn(
        batch, num_heads, max_num_pages,
        device=device,
        dtype=dtype,
    )

    # All requests have the same sequence length
    b_seq_len = torch.full(
        (batch,),
        seq_len,
        device=device,
        dtype=torch.long,
    )

    return page_scores, b_seq_len


def create_sparse_config(ambient_head_count_options: list, critical_top_count_options: list) -> SparseConfig:
    """
    Create sparse configuration for candidate generation.

    Args:
        ambient_head_count_options: List of head count options
        critical_top_count_options: List of critical count options

    Returns:
        SparseConfig with dynamic sparse options
    """
    config = SparseConfig(
        autotuner_enabled=True,
        token_budget=TOKEN_BUDGET,
        ambient_head_count_options=ambient_head_count_options,
        critical_top_count_options=critical_top_count_options,
    )
    return config


def benchmark_with_cuda_events(
    func,
    *args,
    num_warmup: int = 10,
    num_iterations: int = 100,
    **kwargs,
) -> dict:
    """
    Benchmark function execution time using CUDA events.

    Args:
        func: Function to benchmark
        *args: Positional arguments to pass to func
        num_warmup: Number of warmup iterations
        num_iterations: Number of benchmark iterations
        **kwargs: Keyword arguments to pass to func

    Returns:
        Dictionary with timing statistics
    """
    # Warmup iterations
    for _ in range(num_warmup):
        func(*args, **kwargs)

    # Synchronize before benchmarking
    torch.cuda.synchronize()

    # Create CUDA events for timing
    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(num_iterations)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(num_iterations)]

    # Benchmark iterations
    for i in range(num_iterations):
        start_events[i].record()
        func(*args, **kwargs)
        end_events[i].record()

    # Synchronize to ensure all events are recorded
    torch.cuda.synchronize()

    # Compute elapsed times (in milliseconds)
    elapsed_times = [
        start_events[i].elapsed_time(end_events[i])
        for i in range(num_iterations)
    ]

    # Convert to tensor for statistics
    elapsed_times_tensor = torch.tensor(elapsed_times)

    return {
        "mean_ms": elapsed_times_tensor.mean().item(),
        "std_ms": elapsed_times_tensor.std().item(),
        "min_ms": elapsed_times_tensor.min().item(),
        "max_ms": elapsed_times_tensor.max().item(),
        "median_ms": elapsed_times_tensor.median().item(),
        "p95_ms": torch.quantile(elapsed_times_tensor, 0.95).item(),
        "p99_ms": torch.quantile(elapsed_times_tensor, 0.99).item(),
    }


# ============================================================================
# Main Test
# ============================================================================

def main():
    """Run the dynamic sparse latency test."""
    print("=" * 100)
    print("Dynamic Sparse Latency Test")
    print("=" * 100)
    print()

    # Print configuration
    print("Configuration:")
    print(f"  Total head count: {TOTAL_HEAD_COUNT}")
    print(f"  Candidate head counts: {CANDIDATE_HEAD_COUNTS}")
    print(f"  Token budget: {TOKEN_BUDGET}")
    print(f"  Candidate critical ratios: {[f'{r*100:.1f}%' for r in CANDIDATE_CRITICAL_RATIOS]}")
    critical_top_counts = compute_critical_top_counts(TOKEN_BUDGET, CANDIDATE_CRITICAL_RATIOS)
    print(f"  Candidate critical top counts: {critical_top_counts}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Sequence length per request: {SEQ_LEN_PER_REQUEST}")
    print(f"  Page size: {PAGE_SIZE}")
    print(f"  Device: {DEVICE}")
    print(f"  Data type: {DTYPE}")
    print(f"  Warmup iterations: {NUM_WARMUP_ITERATIONS}")
    print(f"  Benchmark iterations: {NUM_BENCHMARK_ITERATIONS}")
    print()

    # Check CUDA availability
    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available. This test requires a GPU.")
        return

    print(f"GPU: {torch.cuda.get_device_name()}")
    print()

    # Create sparse configuration
    config = create_sparse_config(CANDIDATE_HEAD_COUNTS, critical_top_counts)

    # ========================================================================
    # Benchmark 1: generate_candidates
    # ========================================================================
    print("=" * 100)
    print("Benchmark 1: generate_candidates")
    print("=" * 100)
    print()

    print(f"Testing generate_candidates with {len(CANDIDATE_HEAD_COUNTS)} head options "
          f"and {len(critical_top_counts)} critical options...")
    print(f"Expected number of candidates: {len(CANDIDATE_HEAD_COUNTS) * len(critical_top_counts)}")
    print()

    results_generate = benchmark_with_cuda_events(
        generate_candidates,
        config,
        TOTAL_HEAD_COUNT,
        PAGE_SIZE,
        num_warmup=NUM_WARMUP_ITERATIONS,
        num_iterations=NUM_BENCHMARK_ITERATIONS,
    )

    # Generate candidates once to show details
    candidates = generate_candidates(config, TOTAL_HEAD_COUNT, PAGE_SIZE)
    print(f"Generated {len(candidates)} candidates:")
    for i, cand in enumerate(candidates):
        print(f"  {i+1:2d}. key_top_count={cand.key_top_count:4d}, "
              f"critical_top_count={cand.critical_top_count:3d}, "
              f"ambient_head_count={cand.ambient_head_count:3d}")
    print()

    print("generate_candidates Results:")
    print(f"  Mean time:   {results_generate['mean_ms']:.4f} ms")
    print(f"  Std dev:     {results_generate['std_ms']:.4f} ms")
    print(f"  Min time:    {results_generate['min_ms']:.4f} ms")
    print(f"  Max time:    {results_generate['max_ms']:.4f} ms")
    print(f"  Median time: {results_generate['median_ms']:.4f} ms")
    print(f"  P95 time:    {results_generate['p95_ms']:.4f} ms")
    print(f"  P99 time:    {results_generate['p99_ms']:.4f} ms")
    print()

    if not candidates:
        print("ERROR: No candidates generated. Check configuration.")
        return

    # ========================================================================
    # Benchmark 2: evaluate_candidates
    # ========================================================================
    print("=" * 100)
    print("Benchmark 2: evaluate_candidates")
    print("=" * 100)
    print()

    # Create synthetic input data
    max_num_pages = (SEQ_LEN_PER_REQUEST + PAGE_SIZE - 1) // PAGE_SIZE
    print(f"Creating synthetic input data:")
    print(f"  Page scores shape: [{BATCH_SIZE}, {TOTAL_HEAD_COUNT}, {max_num_pages}]")
    print(f"  Sequence lengths shape: [{BATCH_SIZE}]")
    print()

    page_scores, b_seq_len = create_synthetic_page_scores(
        BATCH_SIZE,
        TOTAL_HEAD_COUNT,
        SEQ_LEN_PER_REQUEST,
        PAGE_SIZE,
        DEVICE,
        DTYPE,
    )

    print(f"Testing evaluate_candidates with {len(candidates)} candidates...")
    print()

    results_evaluate = benchmark_with_cuda_events(
        evaluate_candidates,
        candidates,
        page_scores,
        b_seq_len,
        PAGE_SIZE,
        layer_idx=0,
        verbose=False,
        num_warmup=NUM_WARMUP_ITERATIONS,
        num_iterations=NUM_BENCHMARK_ITERATIONS,
    )

    print("evaluate_candidates Results:")
    print(f"  Mean time:   {results_evaluate['mean_ms']:.4f} ms")
    print(f"  Std dev:     {results_evaluate['std_ms']:.4f} ms")
    print(f"  Min time:    {results_evaluate['min_ms']:.4f} ms")
    print(f"  Max time:    {results_evaluate['max_ms']:.4f} ms")
    print(f"  Median time: {results_evaluate['median_ms']:.4f} ms")
    print(f"  P95 time:    {results_evaluate['p95_ms']:.4f} ms")
    print(f"  P99 time:    {results_evaluate['p99_ms']:.4f} ms")
    print()

    # Run once with verbose to show selected candidate
    print("Sample evaluation (verbose mode):")
    print("-" * 100)
    best_candidate = evaluate_candidates(
        candidates,
        page_scores,
        b_seq_len,
        PAGE_SIZE,
        layer_idx=0,
        verbose=True,
    )

    # ========================================================================
    # Summary
    # ========================================================================
    print("=" * 100)
    print("Summary")
    print("=" * 100)
    print()
    print(f"Number of candidates: {len(candidates)}")
    print()
    print("Latency Comparison:")
    print(f"  generate_candidates:  {results_generate['mean_ms']:.4f} ± {results_generate['std_ms']:.4f} ms")
    print(f"  evaluate_candidates:  {results_evaluate['mean_ms']:.4f} ± {results_evaluate['std_ms']:.4f} ms")
    print(f"  Total:                {results_generate['mean_ms'] + results_evaluate['mean_ms']:.4f} ms")
    print()
    print("Ratio:")
    print(f"  evaluate/generate:    {results_evaluate['mean_ms'] / results_generate['mean_ms']:.2f}x")
    print()
    print("=" * 100)


if __name__ == "__main__":
    main()
