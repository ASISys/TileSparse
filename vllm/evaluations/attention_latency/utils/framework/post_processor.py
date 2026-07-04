# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Post-processing module for attention latency benchmark results.

Processes raw benchmark results and generates:
- Summary statistics across test cases
- Comparative analysis between operators
- CSV export for easy analysis
"""

import csv
import json
import logging
from dataclasses import asdict
from pathlib import Path

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

try:
    from tqdm import tqdm
except ImportError:
    # Fallback to simple iteration if tqdm not available
    def tqdm(iterable, **kwargs):
        return iterable

from .config import BenchmarkConfig, BenchmarkResult

logger = logging.getLogger(__name__)


class PostProcessor:
    """Processes and aggregates benchmark results."""

    def __init__(self, config: BenchmarkConfig):
        """Initialize post-processor.

        Args:
            config: Benchmark configuration
        """
        self.config = config

    def process(self) -> None:
        """Process all benchmark results and generate summary reports."""
        logger.info("Starting post-processing")

        # Process individual results
        all_results = self._collect_results()

        # Generate summary CSV
        self._generate_summary_csv(all_results)

        # Generate comparison reports
        self._generate_comparison_reports(all_results)

        logger.info("Post-processing completed")

    def _collect_results(self) -> dict[str, dict[str, BenchmarkResult]]:
        """Collect all benchmark results from run directory.

        Returns:
            Nested dict: operator_name -> test_case_name -> BenchmarkResult
        """
        all_results = {}

        for operator_config in tqdm(self.config.operators, desc="Collecting results"):
            operator_name = operator_config.name
            all_results[operator_name] = {}

            for test_case in self.config.test_cases:
                test_case_name = test_case.name
                result_path = self.config.to_stage_specific_path(
                    "run", operator_name, test_case_name
                )

                if not result_path.exists():
                    logger.warning(f"Result file not found: {result_path}")
                    continue

                with open(result_path, "r", encoding="utf-8") as f:
                    result_dict = json.load(f)
                    result = BenchmarkResult(**result_dict)
                    all_results[operator_name][test_case_name] = result

                    # Save to post_processed directory
                    post_processed_path = self.config.to_stage_specific_path(
                        "post_process", operator_name, test_case_name
                    )
                    with open(post_processed_path, "w", encoding="utf-8") as pf:
                        json.dump(asdict(result), pf, indent=2)

        return all_results

    def _generate_summary_csv(
        self,
        all_results: dict[str, dict[str, BenchmarkResult]]
    ) -> None:
        """Generate summary CSV with latency metrics.

        Args:
            all_results: Collected benchmark results
        """
        csv_path = self.config.post_processed_path / "summary.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)

        test_case_names = [tc.name for tc in self.config.test_cases]

        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)

            # Write header
            header = ["Operator"] + test_case_names + ["Average"]
            writer.writerow(header)

            # Write latency data
            for operator_name, results in all_results.items():
                row = [operator_name]
                latencies = []

                for test_case_name in test_case_names:
                    if test_case_name in results:
                        latency = results[test_case_name].mean_latency_ms
                        row.append(f"{latency:.3f}")
                        latencies.append(latency)
                    else:
                        row.append("N/A")

                # Add average
                if latencies:
                    if NUMPY_AVAILABLE:
                        avg_latency = np.mean(latencies)
                    else:
                        avg_latency = sum(latencies) / len(latencies)
                    row.append(f"{avg_latency:.3f}")
                else:
                    row.append("N/A")

                writer.writerow(row)

        logger.info(f"Summary CSV saved to {csv_path}")

    def _generate_comparison_reports(
        self,
        all_results: dict[str, dict[str, BenchmarkResult]]
    ) -> None:
        """Generate detailed comparison reports between operators.

        Args:
            all_results: Collected benchmark results
        """
        if len(self.config.operators) < 2:
            logger.info("Skipping comparison report (need at least 2 operators)")
            return

        comparison_path = self.config.post_processed_path / "comparison.csv"

        with open(comparison_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)

            # Header
            writer.writerow([
                "Test Case",
                "Operator 1",
                "Latency 1 (ms)",
                "Operator 2",
                "Latency 2 (ms)",
                "Speedup",
                "Improvement (%)"
            ])

            operators = list(all_results.keys())
            baseline_operator = operators[0]

            for test_case in self.config.test_cases:
                test_case_name = test_case.name

                if test_case_name not in all_results[baseline_operator]:
                    continue

                baseline_latency = all_results[baseline_operator][test_case_name].mean_latency_ms

                for operator_name in operators[1:]:
                    if test_case_name not in all_results[operator_name]:
                        continue

                    current_latency = all_results[operator_name][test_case_name].mean_latency_ms
                    speedup = baseline_latency / current_latency
                    improvement = ((baseline_latency - current_latency) / baseline_latency) * 100

                    writer.writerow([
                        test_case_name,
                        baseline_operator,
                        f"{baseline_latency:.3f}",
                        operator_name,
                        f"{current_latency:.3f}",
                        f"{speedup:.2f}x",
                        f"{improvement:+.1f}%"
                    ])

        logger.info(f"Comparison report saved to {comparison_path}")
