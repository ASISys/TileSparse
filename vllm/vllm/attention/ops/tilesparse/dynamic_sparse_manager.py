# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Dynamic Sparse Configuration Manager

This module provides per-layer configuration management for dynamic sparse attention.
Each layer maintains its own iteration counter and current sparse configuration,
allowing independent dynamic adjustment of sparse parameters.

Key components:
- SparseCandidate: Data class for candidate sparse configurations
- LayerSparseConfigManager: Per-layer manager for sparse configuration state
- LayerManagerRegistry: Global registry for accessing layer managers
"""

from dataclasses import dataclass
from typing import Optional, Dict, Tuple

from .sparse_config import SparseConfig


@dataclass
class SparseCandidate:
    """
    Candidate sparse configuration for dynamic selection.

    Attributes:
        key_top_count: Number of key tokens to keep (aligned to page_size)
        critical_top_count: Number of critical tokens (aligned to page_size)
        ambient_head_count: Number of Q heads to keep (aligned to 16)
        estimated_coverage: Estimated attention weight coverage ratio
    """
    key_top_count: int
    critical_top_count: int
    ambient_head_count: int
    estimated_coverage: float = 0.0


class LayerSparseConfigManager:
    """
    Per-layer manager for dynamic sparse configuration.

    This manager tracks:
    - Iteration counter for update interval control
    - Current best candidate configuration
    - Config version for detecting configuration file changes

    The manager decides when to trigger configuration updates based on:
    1. update_interval: Regular updates every N iterations
    2. config_version: Immediate update when config file changes
    """

    def __init__(self, layer_idx: int, total_head_count: int, page_size: int):
        """
        Initialize the layer sparse config manager.

        Args:
            layer_idx: Layer index for this manager
            total_head_count: Total number of Q heads in this layer
            page_size: Page size for key/critical alignment
        """
        self.layer_idx = layer_idx
        self.total_head_count = total_head_count
        self.page_size = page_size

        # State tracking
        self._iteration_counter = 0
        self._current_candidate: Optional[SparseCandidate] = None
        self._last_config_version = -1  # For detecting config file changes

    def should_update(self, config: SparseConfig, config_version: int) -> bool:
        """
        Determine if configuration should be updated.

        Updates are triggered when:
        1. Config file has changed (version mismatch)
        2. Iteration counter hits update_interval

        Args:
            config: Current sparse configuration
            config_version: Current config file version

        Returns:
            True if configuration should be updated
        """
        if not config.autotuner_enabled:
            return False

        # Trigger immediately when config file changes
        if config_version != self._last_config_version:
            return True

        # Trigger on update interval
        return self._iteration_counter % config.update_interval == 0

    def get_sparse_params(
        self, config: SparseConfig
    ) -> Tuple[Optional[int], Optional[int], Optional[int]]:
        """
        Get current sparse parameters.

        Returns the dynamically selected configuration if available,
        otherwise falls back to static configuration.

        Args:
            config: Current sparse configuration (for fallback)

        Returns:
            Tuple of (key_top_count, critical_top_count, ambient_head_count)
        """
        if self._current_candidate is not None:
            return (
                self._current_candidate.key_top_count,
                self._current_candidate.critical_top_count,
                self._current_candidate.ambient_head_count,
            )
        # Fallback to static configuration
        return config.key_top_count, config.critical_top_count, config.ambient_head_count

    def update_candidate(self, candidate: SparseCandidate, config_version: int):
        """
        Update the current best candidate configuration.

        Note: Detailed logging (coverage comparison table) is done in
        autotuner.py::evaluate_candidates() before calling this method.

        Args:
            candidate: New best candidate from evaluation
            config_version: Config version at time of evaluation
        """
        self._current_candidate = candidate
        self._last_config_version = config_version

    def step(self):
        """Increment the iteration counter."""
        self._iteration_counter += 1

    def get_iteration_count(self) -> int:
        """Get current iteration count."""
        return self._iteration_counter


class LayerManagerRegistry:
    """
    Global registry for layer sparse config managers.

    This singleton-like registry provides access to per-layer managers,
    creating them on first access with the specified parameters.
    """

    _managers: Dict[int, LayerSparseConfigManager] = {}

    @classmethod
    def get_manager(
        cls, layer_idx: int, total_head_count: int, page_size: int
    ) -> LayerSparseConfigManager:
        """
        Get or create a manager for the specified layer.

        Args:
            layer_idx: Layer index
            total_head_count: Total number of Q heads
            page_size: Page size for alignment

        Returns:
            LayerSparseConfigManager for the specified layer
        """
        if layer_idx not in cls._managers:
            cls._managers[layer_idx] = LayerSparseConfigManager(
                layer_idx, total_head_count, page_size
            )
        return cls._managers[layer_idx]

    @classmethod
    def reset(cls):
        """Reset all managers (for testing purposes)."""
        cls._managers.clear()

    @classmethod
    def get_all_managers(cls) -> Dict[int, LayerSparseConfigManager]:
        """Get all registered managers."""
        return cls._managers
