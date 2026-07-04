# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Configuration system for attention latency benchmarking.

This module defines configuration classes for:
- AttentionOpConfig: Parameters for attention operator testing
- BenchmarkConfig: Overall benchmark configuration including operators, test cases, and output paths
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass
class AttentionOpConfig:
    """Configuration for a single attention operator implementation.

    Attributes:
        name: Identifier for this operator configuration
        implementation: Which implementation to use
            - 'triton_mla': Standard Triton MLA attention (dense, fused)
            - 'plain_decode': Plain (non-fused) step-by-step attention (dense)
            - 'sparse_qk_plain': Sparse plain attention (non-fused, stores QK/weights)
            - 'sparse_flash': Sparse Flash Attention (fused, memory-efficient)
        num_kv_splits: Number of KV cache splits for parallel processing
        page_size: Size of memory pages for KV cache
        logit_cap: Logit capping value (0.0 means no capping)

        # Sparse attention configuration (used for 'sparse_qk_plain' and 'sparse_flash')
        key_top_count: Number of key tokens to keep (None = keep all, no sparsification)
        critical_top_count: Number of critical tokens that use all Q heads (None = all tokens are critical)
                        NOTE: This includes special pages (last, second-to-last)
        ambient_head_count: Number of Q heads to use for non-critical pages (None = use all heads)
    """
    name: str
    implementation: Literal["triton_mla", "plain_decode", "sparse_flash"] = "triton_mla"
    num_kv_splits: int = 8
    page_size: int = 16
    logit_cap: float = 0.0

    # Sparse attention configuration
    key_top_count: int | None = None
    critical_top_count: int | None = None
    ambient_head_count: int | None = None


@dataclass
class TestCase:
    """Configuration for a single benchmark test case.

    Attributes:
        name: Identifier for this test case
        batch_size: Number of sequences in batch
        num_q_heads: Number of query heads
        head_dim: Dimension of each attention head
        seq_len: Sequence length (context length)
        dtype: Data type for tensors ('float16', 'bfloat16', 'float32')

    Note:
        MLA (Multi-head Latent Attention) architecture uses a single KV head,
        so num_kv_heads is fixed to 1 and not configurable.
    """
    name: str
    batch_size: int = 1
    num_q_heads: int = 64
    head_dim: int = 128
    seq_len: int = 4096
    dtype: Literal["float16", "bfloat16", "float32"] = "float16"

    def __post_init__(self):
        """Validate configuration constraints."""
        assert self.batch_size > 0, "batch_size must be positive"
        assert self.seq_len > 0, "seq_len must be positive"


@dataclass
class BenchmarkConfig:
    """Main configuration for attention latency benchmarking.

    Attributes:
        operators: List of operator configurations to benchmark
        test_cases: List of test cases to run
        num_warmup_runs: Number of warmup iterations before timing
        num_benchmark_runs: Number of timed iterations for averaging
        output_dir: Base directory for saving results
        pipeline_stages: List of stages to execute ('run', 'post_process', 'plot')
        cuda_visible_devices: CUDA device IDs to use (e.g., "0", "0,1", None for all)
    """
    operators: list[AttentionOpConfig]
    test_cases: list[TestCase]
    num_warmup_runs: int = 10
    num_benchmark_runs: int = 100
    output_dir: Path = Path(__file__).resolve().parents[2] / ".local"  # Point to attention_latency/.local
    pipeline_stages: list[str] = field(
        default_factory=lambda: ["run", "post_process", "plot"]
    )
    cuda_visible_devices: str | None = None

    def __post_init__(self):
        """Create output directories and set CUDA environment variables."""
        # Set CUDA_VISIBLE_DEVICES if specified
        if self.cuda_visible_devices is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = self.cuda_visible_devices
            import logging
            logger = logging.getLogger(__name__)
            logger.info(f"Set CUDA_VISIBLE_DEVICES={self.cuda_visible_devices}")

        # Create output directories
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @property
    def run_path(self) -> Path:
        """Directory for raw benchmark results."""
        return self.output_dir / "run"

    @property
    def post_processed_path(self) -> Path:
        """Directory for processed results."""
        return self.output_dir / "post_processed"

    @property
    def plot_path(self) -> Path:
        """Directory for generated plots."""
        return self.output_dir / "plot"

    def to_stage_specific_path(
        self,
        stage: str,
        operator_name: str,
        test_case_name: str
    ) -> Path:
        """Generate path for a specific stage, operator, and test case.

        Args:
            stage: Pipeline stage name
            operator_name: Operator configuration name
            test_case_name: Test case name

        Returns:
            Path object for the result file
        """
        match stage:
            case "run":
                path = self.run_path / operator_name / f"{test_case_name}.json"
            case "post_process":
                path = self.post_processed_path / operator_name / f"{test_case_name}.json"
            case "plot":
                path = self.plot_path / operator_name / f"{test_case_name}.pdf"
            case _:
                raise ValueError(f"Unknown stage name: {stage}")

        path.parent.mkdir(parents=True, exist_ok=True)
        return path


@dataclass
class BenchmarkResult:
    """Results from a single benchmark run.

    Attributes:
        operator_name: Name of the operator configuration used
        test_case_name: Name of the test case
        mean_latency_ms: Mean latency across runs (milliseconds)
        std_latency_ms: Standard deviation of latency (milliseconds)
        min_latency_ms: Minimum latency observed (milliseconds)
        max_latency_ms: Maximum latency observed (milliseconds)
        num_runs: Number of timed runs performed
        throughput_tokens_per_sec: Estimated throughput in tokens/second
    """
    operator_name: str
    test_case_name: str
    mean_latency_ms: float
    std_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    num_runs: int
    throughput_tokens_per_sec: float | None = None
