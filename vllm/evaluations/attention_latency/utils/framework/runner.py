# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Benchmark runner for attention operator latency testing.

This module implements the core benchmarking logic:
- Constructs test tensors matching the configuration
- Runs warmup and timed iterations
- Measures latency using CUDA events for accuracy
- Saves results to JSON files
"""

import json
import logging
from dataclasses import asdict
from typing import Callable

try:
    import numpy as np
except ImportError:
    # Fallback numpy-like functions
    class NumpyFallback:
        @staticmethod
        def array(x):
            return x
        @staticmethod
        def mean(x):
            return sum(x) / len(x) if x else 0.0
        @staticmethod
        def std(x):
            if not x:
                return 0.0
            mean = sum(x) / len(x)
            return (sum((xi - mean) ** 2 for xi in x) / len(x)) ** 0.5
        @staticmethod
        def min(x):
            return min(x) if x else 0.0
        @staticmethod
        def max(x):
            return max(x) if x else 0.0
    np = NumpyFallback()

import torch

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

import torch.cuda.nvtx as nvtx

from .config import AttentionOpConfig, BenchmarkConfig, BenchmarkResult, TestCase
from ..attention_ops import (
    decode_attention_fwd,
    plain_decode_attention_fwd_grouped,
    triton_sparse_decode_attention_fwd_grouped,
)

logger = logging.getLogger(__name__)


class AttentionBenchmarkRunner:
    """Runner for executing attention operator benchmarks."""

    def __init__(self, config: BenchmarkConfig):
        """Initialize the benchmark runner.

        Args:
            config: Benchmark configuration
        """
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if not torch.cuda.is_available():
            logger.warning("CUDA not available, benchmarks will run on CPU (results may not be accurate)")

    def run(self) -> None:
        """Execute all benchmarks according to configuration."""
        logger.info(f"Starting benchmarks with {len(self.config.operators)} operators "
                    f"and {len(self.config.test_cases)} test cases")

        profile = torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
        )
        profile.start()

        for operator_config in tqdm(self.config.operators, desc="Operators"):
            for test_case in tqdm(self.config.test_cases, desc="Test Cases", leave=False):
                result = self._benchmark_single(operator_config, test_case)
                self._save_result(result)

        profile.stop()

        logger.info("All benchmarks completed")

    def _benchmark_single(
        self,
        operator_config: AttentionOpConfig,
        test_case: TestCase
    ) -> BenchmarkResult:
        """Run benchmark for a single operator and test case.

        Args:
            operator_config: Operator configuration
            test_case: Test case configuration

        Returns:
            BenchmarkResult containing timing statistics
        """
        logger.info(f"Benchmarking {operator_config.name} on {test_case.name}")

        # NVTX range for entire benchmark
        nvtx_label = f"Benchmark_{operator_config.name}_{test_case.name}"
        with nvtx.range(nvtx_label, color="blue"):
            # Prepare test data
            with nvtx.range(f"PrepareData_{test_case.name}", color="green"):
                test_data = self._prepare_test_data(test_case, operator_config)

            # Get operator function
            operator_fn = self._get_operator_function(operator_config)

            # Warmup runs
            logger.debug(f"Running {self.config.num_warmup_runs} warmup iterations")
            with nvtx.range(f"Warmup_{test_case.name}", color="yellow"):
                for i in range(self.config.num_warmup_runs):
                    with nvtx.range(f"WarmupIter_{i}", color="orange"):
                        operator_fn(**test_data)

            # Synchronize before timing
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            # Timed runs
            logger.debug(f"Running {self.config.num_benchmark_runs} timed iterations")
            latencies_ms = []

            with nvtx.range(f"TimedRuns_{test_case.name}", color="red"):
                for i in range(self.config.num_benchmark_runs):
                    latency = self._measure_single_run(
                        operator_fn, test_data,
                        operator_config.name, test_case.name, i
                    )
                    latencies_ms.append(latency)

        # Compute statistics
        latencies_array = np.array(latencies_ms)
        mean_latency = float(np.mean(latencies_array))
        std_latency = float(np.std(latencies_array))
        min_latency = float(np.min(latencies_array))
        max_latency = float(np.max(latencies_array))

        # Estimate throughput (tokens per second)
        # For decode attention, we process batch_size tokens per forward pass
        tokens_per_run = test_case.batch_size
        throughput = (tokens_per_run / mean_latency) * 1000.0  # Convert ms to seconds

        result = BenchmarkResult(
            operator_name=operator_config.name,
            test_case_name=test_case.name,
            mean_latency_ms=mean_latency,
            std_latency_ms=std_latency,
            min_latency_ms=min_latency,
            max_latency_ms=max_latency,
            num_runs=self.config.num_benchmark_runs,
            throughput_tokens_per_sec=throughput
        )

        logger.info(f"Result: {mean_latency:.3f} ± {std_latency:.3f} ms "
                    f"(throughput: {throughput:.1f} tokens/sec)")

        return result

    def _measure_single_run(
        self,
        operator_fn: Callable,
        test_data: dict,
        operator_name: str = "unknown",
        test_case_name: str = "unknown",
        iteration: int = 0
    ) -> float:
        """Measure latency of a single operator run using CUDA events.

        Args:
            operator_fn: Operator function to benchmark
            test_data: Dictionary of input tensors
            operator_name: Name of operator for NVTX labeling
            test_case_name: Name of test case for NVTX labeling
            iteration: Iteration number for NVTX labeling

        Returns:
            Latency in milliseconds
        """
        nvtx_label = f"{operator_name}_{test_case_name}_iter{iteration}"

        with nvtx.range(nvtx_label, color="cyan"):
            if torch.cuda.is_available():
                # Use CUDA events for accurate timing
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                torch.cuda._sleep(int(2.0 * 1e6))
                start_event.record()
                with nvtx.range(f"OpExec_{nvtx_label}", color="magenta"):
                    operator_fn(**test_data)
                end_event.record()

                torch.cuda.synchronize()
                latency_ms = start_event.elapsed_time(end_event)
            else:
                # Fallback to CPU timing (less accurate)
                import time
                start_time = time.perf_counter()
                operator_fn(**test_data)
                end_time = time.perf_counter()
                latency_ms = (end_time - start_time) * 1000.0

        return latency_ms

    def _prepare_test_data(
        self,
        test_case: TestCase,
        operator_config: AttentionOpConfig
    ) -> dict:
        """Prepare input tensors for benchmarking.

        Args:
            test_case: Test case configuration
            operator_config: Operator configuration

        Returns:
            Dictionary of tensors matching decode_attention_fwd signature
        """
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        dtype = dtype_map[test_case.dtype]

        batch_size = test_case.batch_size
        num_q_heads = test_case.num_q_heads
        num_kv_heads = 1  # MLA uses a single KV head
        head_dim = test_case.head_dim
        seq_len = test_case.seq_len
        page_size = operator_config.page_size
        num_kv_splits = operator_config.num_kv_splits

        # Calculate number of pages needed
        num_pages = (seq_len + page_size - 1) // page_size
        total_pages = batch_size * num_pages

        # Create input tensors
        # q: [batch_size, num_q_heads, head_dim]
        q = torch.randn(
            batch_size, num_q_heads, head_dim,
            dtype=dtype, device=self.device
        )

        # k_buffer, v_buffer: [total_pages, page_size, 1, head_dim] (MLA uses single KV head)
        k_buffer = torch.randn(
            total_pages, page_size, num_kv_heads, head_dim,
            dtype=dtype, device=self.device
        )
        v_buffer = torch.randn(
            total_pages, page_size, num_kv_heads, head_dim,
            dtype=dtype, device=self.device
        )

        # Output tensors
        # o: [batch_size, num_q_heads, head_dim]
        o = torch.empty(
            batch_size, num_q_heads, head_dim,
            dtype=dtype, device=self.device
        )

        # lse: [batch_size, num_q_heads] (log-sum-exp for numerical stability)
        lse = torch.empty(
            batch_size, num_q_heads,
            dtype=torch.float32, device=self.device
        )

        # req_to_token: [batch_size, num_pages] - maps requests to page indices
        req_to_token = torch.arange(
            total_pages, dtype=torch.int32, device=self.device
        ).reshape(batch_size, num_pages)

        # b_seq_len: [batch_size] - actual sequence length for each batch
        b_seq_len = torch.full(
            (batch_size,), seq_len, dtype=torch.int32, device=self.device
        )

        # attn_logits: [batch_size, num_q_heads, num_kv_splits, head_dim + 1]
        # The +1 is for storing log-sum-exp values
        attn_logits = torch.empty(
            batch_size, num_q_heads, num_kv_splits, head_dim + 1,
            dtype=torch.float32, device=self.device
        )

        # Attention scale factor
        sm_scale = 1.0 / (head_dim ** 0.5)

        # Pre-compute max_seq_len on CPU to avoid CUDA sync in attention kernel
        max_seq_len = seq_len  # In test case, all sequences have the same length

        test_data = {
            "q": q,
            "k_buffer": k_buffer,
            "v_buffer": v_buffer,
            "o": o,
            "lse": lse,
            "req_to_token": req_to_token,
            "b_seq_len": b_seq_len,
            "attn_logits": attn_logits,
            "num_kv_splits": num_kv_splits,
            "sm_scale": sm_scale,
            "page_size": page_size,
            "logit_cap": operator_config.logit_cap,
        }

        # Add sparse attention configuration if using sparse implementation
        if operator_config.implementation in ["sparse_qk_plain", "sparse_flash"]:
            test_data.update({
                "key_top_count": operator_config.key_top_count,
                "critical_top_count": operator_config.critical_top_count,
                "ambient_head_count": operator_config.ambient_head_count,
                "max_seq_len": max_seq_len,  # Pass pre-computed max_seq_len
            })

        return test_data

    def _get_operator_function(self, operator_config: AttentionOpConfig) -> Callable:
        """Get the operator function based on configuration.

        Args:
            operator_config: Operator configuration

        Returns:
            Callable operator function
        """
        if operator_config.implementation == "triton_mla":
            return decode_attention_fwd
        elif operator_config.implementation == "plain_decode":
            return plain_decode_attention_fwd_grouped
        elif operator_config.implementation == "sparse_flash":
            return triton_sparse_decode_attention_fwd_grouped
        else:
            raise ValueError(f"Unknown implementation: {operator_config.implementation}")

    def _save_result(self, result: BenchmarkResult) -> None:
        """Save benchmark result to JSON file.

        Args:
            result: Benchmark result to save
        """
        path = self.config.to_stage_specific_path(
            "run",
            result.operator_name,
            result.test_case_name
        )

        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(result), f, indent=2)

        logger.debug(f"Saved result to {path}")
