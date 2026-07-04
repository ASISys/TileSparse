# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Pipeline orchestration for attention latency benchmarking.

Coordinates execution of benchmark stages:
1. run: Execute benchmarks
2. post_process: Analyze and aggregate results
3. plot: Generate visualizations
"""

import logging
from typing import Any

from .config import BenchmarkConfig
from .plotter import Plotter
from .post_processor import PostProcessor
from .runner import AttentionBenchmarkRunner

logger = logging.getLogger(__name__)


class Pipeline:
    """Orchestrates the benchmark pipeline execution."""

    def __init__(self, config: BenchmarkConfig):
        """Initialize pipeline with configuration.

        Args:
            config: Benchmark configuration
        """
        self.config = config
        self.runner = AttentionBenchmarkRunner(config)
        self.post_processor = PostProcessor(config)
        self.plotter = Plotter(config)

    def execute(self) -> None:
        """Execute all configured pipeline stages."""
        logger.info(f"Starting pipeline with stages: {self.config.pipeline_stages}")

        for stage in self.config.pipeline_stages:
            logger.info(f"Executing stage: {stage}")
            self._execute_stage(stage)

        logger.info("Pipeline execution completed")

    def _execute_stage(self, stage: str) -> None:
        """Execute a single pipeline stage.

        Args:
            stage: Stage name to execute

        Raises:
            ValueError: If stage name is unknown
        """
        match stage:
            case "run":
                self.runner.run()
            case "post_process":
                self.post_processor.process()
            case "plot":
                self.plotter.plot()
            case _:
                raise ValueError(f"Unknown pipeline stage: {stage}")


def run_pipeline(config: BenchmarkConfig) -> None:
    """Convenience function to run the complete pipeline.

    Args:
        config: Benchmark configuration
    """
    pipeline = Pipeline(config)
    pipeline.execute()
