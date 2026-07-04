#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Main benchmark script for attention latency testing.

This script contains the experiment configuration and runs the benchmark.
Modify the configuration below to customize your benchmarks.
"""

import logging

from utils.framework import (
    AttentionOpConfig,
    BenchmarkConfig,
    TestCase,
    run_pipeline,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

# ==============================================================================
# Experiment Configuration
# ==============================================================================

# Define operator configurations to benchmark
operators = [
    AttentionOpConfig(
        name="triton_mla_baseline",
        implementation="triton_mla",
        num_kv_splits=8,
        page_size=16,
        logit_cap=0.0,
    ),
    # Add more operator configurations here to compare different settings
    # Example:
    # AttentionOpConfig(
    #     name="triton_mla_large_splits",
    #     implementation="triton_mla",
    #     num_kv_splits=16,
    #     page_size=16,
    #     logit_cap=0.0,
    # ),
]

# Define test cases with varying parameters
test_cases = [
    # Small model configuration
    TestCase(
        name="small_4k",
        batch_size=60,
        num_q_heads=128,
        head_dim=576,
        seq_len=4096,
        dtype="bfloat16",
    ),
    # Medium model configuration
    TestCase(
        name="medium_8k",
        batch_size=60,
        num_q_heads=128,
        head_dim=576,
        seq_len=8192,
        dtype="bfloat16",
    ),
    # Large model configuration
    TestCase(
        name="large_16k",
        batch_size=60,
        num_q_heads=128,
        head_dim=576,
        seq_len=16384,
        dtype="bfloat16",
    ),
    # # Test with different batch size
    # TestCase(
    #     name="batch_4_4k",
    #     batch_size=4,
    #     num_q_heads=64,
    #     head_dim=128,
    #     seq_len=4096,
    #     dtype="float16",
    # ),
    # # Test with different head dimension
    # TestCase(
    #     name="head_dim_256_4k",
    #     batch_size=1,
    #     num_q_heads=64,
    #     head_dim=256,
    #     seq_len=4096,
    #     dtype="float16",
    # ),
]

# Create benchmark configuration
config = BenchmarkConfig(
    operators=operators,
    test_cases=test_cases,
    num_warmup_runs=10,
    num_benchmark_runs=100,
    pipeline_stages=["run", "post_process", "plot"],
    cuda_visible_devices="7",  # Use GPU 7, or "0,1" for multi-GPU, None for all
)

# ==============================================================================
# Run Benchmark
# ==============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("Attention Latency Benchmark")
    print("=" * 80)
    print(f"\nConfiguration:")
    print(f"  Operators: {len(config.operators)}")
    for op in config.operators:
        print(f"    - {op.name} (splits={op.num_kv_splits}, page_size={op.page_size})")
    print(f"  Test Cases: {len(config.test_cases)}")
    for tc in config.test_cases:
        print(f"    - {tc.name} (q_heads={tc.num_q_heads}, seq_len={tc.seq_len})")
    print(f"  Warmup Runs: {config.num_warmup_runs}")
    print(f"  Benchmark Runs: {config.num_benchmark_runs}")
    print(f"  Output Directory: {config.output_dir}")
    print()

    # Execute the pipeline
    run_pipeline(config)

    print("\n" + "=" * 80)
    print("Benchmark Completed!")
    print("=" * 80)
    print(f"\nResults saved to: {config.output_dir}")
    print(f"  - Raw results:      {config.run_path}")
    print(f"  - Processed data:   {config.post_processed_path}")
    print(f"  - Visualizations:   {config.plot_path}")
    print("\nView summary:")
    print(f"  cat {config.post_processed_path}/summary.csv")
