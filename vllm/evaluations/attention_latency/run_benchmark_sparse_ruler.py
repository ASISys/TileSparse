#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Sparse attention benchmark script for latency testing.

This script demonstrates how to benchmark sparse attention implementations
with different sparsity configurations.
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
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

# ==============================================================================
# Experiment Configuration - Sparse Attention Benchmarks
# ==============================================================================

# Define operator configurations to benchmark
operators = [
    AttentionOpConfig(
        name="dense_baseline",
        implementation="triton_mla",
        num_kv_splits=4,
        page_size=32,
    ),
    AttentionOpConfig(
        name="K-only",
        implementation="sparse_flash",
        num_kv_splits=4,
        page_size=32,
        logit_cap=0.0,
        key_top_count=1280,
        critical_top_count=1280,
        ambient_head_count=None,
    ),
    AttentionOpConfig(
        name="QK-sparse",
        implementation="sparse_flash",
        num_kv_splits=4,
        page_size=32,
        logit_cap=0.0,
        key_top_count=1440,
        critical_top_count=256,
        ambient_head_count=80,
    ),
]

# Define test cases with varying parameters
test_cases = [
    # Large model configuration - 16K context
    TestCase(
        name="large_16k",
        batch_size=10,
        num_q_heads=128,
        head_dim=576,
        seq_len=16384,
        dtype="bfloat16",
    ),
    # Extra large configuration - 32K context
    # TestCase(
    #     name="xlarge_32k",
    #     batch_size=60,
    #     num_q_heads=128,
    #     head_dim=576,
    #     seq_len=32768,
    #     dtype="bfloat16",
    # ),
]

# Create benchmark configuration
config = BenchmarkConfig(
    operators=operators,
    test_cases=test_cases,
    num_warmup_runs=10,
    num_benchmark_runs=100,
    pipeline_stages=["run", "post_process", "plot"],
    cuda_visible_devices="0",  # Use GPU 0, or "0,1" for multi-GPU, None for all
)

# ==============================================================================
# Run Benchmark
# ==============================================================================

if __name__ == "__main__":
    # Execute the pipeline
    run_pipeline(config)
