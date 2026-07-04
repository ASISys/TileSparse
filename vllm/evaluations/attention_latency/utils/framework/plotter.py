# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Visualization module for attention latency benchmark results.

Generates various plots:
- Latency comparison bar charts
- Throughput comparison charts
- Latency distributions (if detailed data available)
"""

import json
import logging
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    import numpy as np
    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False

from .config import BenchmarkConfig, BenchmarkResult

logger = logging.getLogger(__name__)


class Plotter:
    """Generates visualization plots from benchmark results."""

    def __init__(self, config: BenchmarkConfig):
        """Initialize plotter.

        Args:
            config: Benchmark configuration
        """
        self.config = config
        self.plot_dir = self.config.plot_path
        self.plot_dir.mkdir(parents=True, exist_ok=True)

    def plot(self) -> None:
        """Generate all visualization plots."""
        if not PLOTTING_AVAILABLE:
            logger.warning("Plotting dependencies not available, skipping plot generation")
            return

        logger.info("Generating plots")

        # Collect all results
        all_results = self._collect_results()

        if not all_results:
            logger.warning("No results found, skipping plot generation")
            return

        # Generate plots
        self._plot_latency_comparison(all_results)
        self._plot_throughput_comparison(all_results)
        self._plot_latency_breakdown(all_results)

        logger.info(f"Plots saved to {self.plot_dir}")

    def _collect_results(self) -> dict[str, dict[str, BenchmarkResult]]:
        """Collect all post-processed results.

        Returns:
            Nested dict: operator_name -> test_case_name -> BenchmarkResult
        """
        all_results = {}

        for operator_config in self.config.operators:
            operator_name = operator_config.name
            all_results[operator_name] = {}

            for test_case in self.config.test_cases:
                test_case_name = test_case.name
                result_path = self.config.to_stage_specific_path(
                    "post_process", operator_name, test_case_name
                )

                if not result_path.exists():
                    continue

                with open(result_path, "r", encoding="utf-8") as f:
                    result_dict = json.load(f)
                    all_results[operator_name][test_case_name] = BenchmarkResult(**result_dict)

        return all_results

    def _plot_latency_comparison(
        self,
        all_results: dict[str, dict[str, BenchmarkResult]]
    ) -> None:
        """Generate latency comparison bar chart.

        Args:
            all_results: Collected benchmark results
        """
        test_case_names = [tc.name for tc in self.config.test_cases]
        operator_names = list(all_results.keys())

        if not operator_names:
            return

        # Prepare data
        x = np.arange(len(test_case_names))
        width = 0.8 / len(operator_names)

        fig, ax = plt.subplots(figsize=(12, 6))

        for i, operator_name in enumerate(operator_names):
            latencies = []
            errors = []

            for test_case_name in test_case_names:
                if test_case_name in all_results[operator_name]:
                    result = all_results[operator_name][test_case_name]
                    latencies.append(result.mean_latency_ms)
                    errors.append(result.std_latency_ms)
                else:
                    latencies.append(0)
                    errors.append(0)

            offset = width * (i - len(operator_names) / 2 + 0.5)
            ax.bar(
                x + offset,
                latencies,
                width,
                yerr=errors,
                label=operator_name,
                capsize=3
            )

        ax.set_xlabel("Test Case", fontsize=12)
        ax.set_ylabel("Latency (ms)", fontsize=12)
        ax.set_title("Attention Operator Latency Comparison", fontsize=14, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(test_case_names, rotation=45, ha="right")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        output_path = self.plot_dir / "latency_comparison.pdf"
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()

        logger.info(f"Latency comparison plot saved to {output_path}")

    def _plot_throughput_comparison(
        self,
        all_results: dict[str, dict[str, BenchmarkResult]]
    ) -> None:
        """Generate throughput comparison bar chart.

        Args:
            all_results: Collected benchmark results
        """
        test_case_names = [tc.name for tc in self.config.test_cases]
        operator_names = list(all_results.keys())

        if not operator_names:
            return

        # Prepare data
        x = np.arange(len(test_case_names))
        width = 0.8 / len(operator_names)

        fig, ax = plt.subplots(figsize=(12, 6))

        for i, operator_name in enumerate(operator_names):
            throughputs = []

            for test_case_name in test_case_names:
                if test_case_name in all_results[operator_name]:
                    result = all_results[operator_name][test_case_name]
                    throughput = result.throughput_tokens_per_sec or 0
                    throughputs.append(throughput)
                else:
                    throughputs.append(0)

            offset = width * (i - len(operator_names) / 2 + 0.5)
            ax.bar(x + offset, throughputs, width, label=operator_name)

        ax.set_xlabel("Test Case", fontsize=12)
        ax.set_ylabel("Throughput (tokens/sec)", fontsize=12)
        ax.set_title("Attention Operator Throughput Comparison", fontsize=14, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(test_case_names, rotation=45, ha="right")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        output_path = self.plot_dir / "throughput_comparison.pdf"
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()

        logger.info(f"Throughput comparison plot saved to {output_path}")

    def _plot_latency_breakdown(
        self,
        all_results: dict[str, dict[str, BenchmarkResult]]
    ) -> None:
        """Generate latency breakdown showing min/mean/max.

        Args:
            all_results: Collected benchmark results
        """
        for operator_name, results in all_results.items():
            test_case_names = list(results.keys())
            if not test_case_names:
                continue

            means = [results[tc].mean_latency_ms for tc in test_case_names]
            mins = [results[tc].min_latency_ms for tc in test_case_names]
            maxs = [results[tc].max_latency_ms for tc in test_case_names]

            x = np.arange(len(test_case_names))

            fig, ax = plt.subplots(figsize=(12, 6))

            # Plot min, mean, max as separate lines
            ax.plot(x, means, "o-", label="Mean", linewidth=2, markersize=8)
            ax.fill_between(x, mins, maxs, alpha=0.2, label="Min-Max Range")

            ax.set_xlabel("Test Case", fontsize=12)
            ax.set_ylabel("Latency (ms)", fontsize=12)
            ax.set_title(f"Latency Breakdown - {operator_name}", fontsize=14, fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels(test_case_names, rotation=45, ha="right")
            ax.legend()
            ax.grid(alpha=0.3)

            plt.tight_layout()
            output_path = self.plot_dir / f"latency_breakdown_{operator_name}.pdf"
            plt.savefig(output_path, dpi=300, bbox_inches="tight")
            plt.close()

            logger.info(f"Latency breakdown plot for {operator_name} saved to {output_path}")
