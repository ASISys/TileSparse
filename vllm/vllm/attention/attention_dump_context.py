# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Attention Context Manager for Tensor Dumping

This module provides a context manager system for passing contextual information
(step, layer, DP rank, batch information) from model layers to attention operators.
This enables proper organization of dumped attention tensors with comprehensive
directory structure and metadata.

The context is held in a single module-level global (not thread-local), so it
assumes one active attention context per process at a time. This holds for the
single-threaded engine-core execution used here; it is not safe to share across
threads. It keeps a clean separation between model logic and the attention
operator implementation.

Directory Structure:
    .cache/mla_dump/dump_{run_id}/step_{step_num}/layer_{layer_idx}/batch_{batch_id}/dp_{dp_rank}/

Per-Query Dumping:
The system now supports per-query dumping where each individual query in a batch
gets its own directory. The batch_id in the directory structure corresponds to
the query index within the original batch, enabling fine-grained analysis of
attention patterns for each query separately.

Features:
- Context management for single-thread process
- Smart run ID management with directory reuse
- Configurable dumping via environment variables
- Comprehensive metadata tracking
- Integration with existing DP infrastructure
- Per-query dumping with individual query directories
"""

import logging
import os
import time
import glob
import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional, Dict, Any

import torch
import vllm.envs as envs

logger = logging.getLogger(__name__)

# Global configuration
ATTENTION_DUMP = os.environ.get("ATTENTION_DUMP", "0") == "1"
ATTENTION_DUMP_BASE_DIR = os.environ.get("ATTENTION_DUMP_BASE_DIR", ".local/mla_dump")
MIN_DUMP_STEP = int(os.environ.get("MIN_DUMP_STEP", "3"))

# Context storage for current context information
_current_context = None

# Per-layer step counters for dumping (single-thread, no locks needed)
_layer_step_counters = {}

# Global run ID management
_run_id = None


@dataclass
class AttentionDumpContext:
    """
    Context information for attention tensor dumping.

    Attributes:
        run_id: Unique identifier for this run/session
        layer_step: Layer-specific step counter
        layer_idx: Current layer index
        dp_rank: Data parallel rank
        dp_world_size: Data parallel world size
        batch_id: Current batch identifier
        dump_enabled: Whether dumping is enabled for this context
    """
    run_id: str
    layer_step: int
    layer_idx: int
    dp_rank: int
    dp_world_size: int
    batch_id: Optional[int] = None
    dump_enabled: bool = True


def _initialize_run_directory() -> int:
    """
    Initialize run directory with smart ID management.
    
    This function finds existing dump directories, checks if the highest numbered
    directory contains data files, and either reuses it (if empty) or creates
    the next incremental ID.
    
    Returns:
        int: The run ID to use for this session
    """
    # Ensure base directory exists
    os.makedirs(ATTENTION_DUMP_BASE_DIR, exist_ok=True)

    # Find existing dump directories
    dump_pattern = os.path.join(ATTENTION_DUMP_BASE_DIR, "dump_*")
    existing_dirs = glob.glob(dump_pattern)

    if not existing_dirs:
        # No existing directories, start with ID 1
        return 1

    # Extract numeric IDs from directory names
    run_ids = []
    for dir_path in existing_dirs:
        dir_name = os.path.basename(dir_path)
        match = re.match(r"dump_(\d+)$", dir_name)
        if match:
            run_ids.append(int(match.group(1)))

    if not run_ids:
        # No valid numeric directories found, start with ID 1
        return 1

    # Find the highest existing ID
    max_id = max(run_ids)
    max_dir = os.path.join(ATTENTION_DUMP_BASE_DIR, f"dump_{max_id}")

    # Check if the highest ID directory contains any data files
    if _directory_has_data_files(max_dir):
        # Directory has data, create next incremental ID
        return max_id + 1
    else:
        # Directory is empty, reuse it
        return max_id


def _directory_has_data_files(directory: str) -> bool:
    """
    Check if a directory contains any data files (recursively).
    
    Args:
        directory: Path to the directory to check
        
    Returns:
        bool: True if directory contains data files, False otherwise
    """
    if not os.path.exists(directory):
        return False
    
    # Check for any .pt (tensor) or .json (metadata) files recursively
    for _, _, files in os.walk(directory):
        for file in files:
            if file.endswith(('.pt', '.json')):
                return True
    
    return False


def _get_global_run_id() -> int:
    """
    Get the global run ID, initializing it if necessary.
    
    Returns:
        int: The global run ID for this session
    """
    global _run_id
    
    if _run_id is not None:
        return _run_id
    
    # Initialize the run ID
    _run_id = _initialize_run_directory()
    return _run_id


def _get_next_layer_step(layer_idx: int) -> int:
    """
    Get the next step counter for a specific layer and validate step synchronization.
    
    Args:
        layer_idx: Layer index
        
    Returns:
        Current step count for this layer
        
    Raises:
        AssertionError: If layer synchronization is violated
    """
    # Initialize layer counter if not exists
    if layer_idx not in _layer_step_counters:
        _layer_step_counters[layer_idx] = 0

    # Increment step for current layer
    _layer_step_counters[layer_idx] += 1
    current_step = _layer_step_counters[layer_idx]

    # Validation: Check synchronization with adjacent layers
    if ATTENTION_DUMP:
        # Check previous layer (should have same step count)
        if layer_idx > 0 and (layer_idx - 1) in _layer_step_counters:
            prev_layer_step = _layer_step_counters[layer_idx - 1]
            assert current_step == prev_layer_step, (
                f"Layer synchronization error: layer_{layer_idx} step={current_step} "
                f"but layer_{layer_idx-1} step={prev_layer_step}. "
                f"Layers should process the same forward pass."
            )

        # Check next layer (should be exactly 1 step behind)
        if (layer_idx + 1) in _layer_step_counters:
            next_layer_step = _layer_step_counters[layer_idx + 1]
            assert current_step == next_layer_step + 1, (
                f"Layer synchronization error: layer_{layer_idx} step={current_step} "
                f"but layer_{layer_idx+1} step={next_layer_step}. "
                f"Current layer should be exactly 1 step ahead of next layer."
            )

    return current_step


def get_current_context() -> Optional[AttentionDumpContext]:
    """
    Get the current attention dump context.
    
    Returns:
        AttentionDumpContext if context is set, None otherwise
    """
    return _current_context


def _get_dump_directory(context: AttentionDumpContext) -> str:
    """
    Generate the dump directory path based on context information.

    Args:
        context: Current attention dump context

    Returns:
        Full path to the dump directory
    """
    batch_part = f"batch_{context.batch_id}" if context.batch_id is not None else "batch_unknown"

    dump_dir = os.path.join(
        ATTENTION_DUMP_BASE_DIR,
        f"dump_{context.run_id}",
        f"step_{context.layer_step:04d}",
        f"layer_{context.layer_idx:02d}",
        batch_part,
        f"dp_{context.dp_rank}",
    )

    return dump_dir


@contextmanager
def attention_dump_context(layer_idx: int, batch_id: Optional[int] = None):
    """
    Context manager for setting attention dump context.

    This context manager should be used in model layers to provide
    contextual information to attention operators for proper tensor dumping.

    Args:
        layer_idx: Current layer index
        batch_id: Optional batch identifier

    Example:
        with attention_dump_context(layer_idx=5, batch_id=0):
            # Attention computations here will have access to context
            attn_output = self.attention(query, key, value)
    """
    global _current_context

    # Get DP information from environment variables
    dp_rank = envs.VLLM_DP_RANK
    # For DP world size, we can get from environment or default to 1
    # In typical DP setups, this would need to be set via environment variable
    dp_world_size = int(os.environ.get("VLLM_DP_WORLD_SIZE", "1"))

    # Get global run ID (initialized once per session)
    run_id = str(_get_global_run_id())

    # Get next layer-specific step
    layer_step = _get_next_layer_step(layer_idx)

    # Create context
    context = AttentionDumpContext(
        run_id=run_id,
        layer_step=layer_step,
        layer_idx=layer_idx,
        dp_rank=dp_rank,
        dp_world_size=dp_world_size,
        batch_id=batch_id,
        dump_enabled=layer_step > MIN_DUMP_STEP
    )

    # Set context
    old_context = _current_context
    _current_context = context

    try:
        yield context
    finally:
        # Restore previous context
        _current_context = old_context


def should_dump_tensors() -> bool:
    """
    Check if tensor dumping should be performed based on current context.

    Returns:
        True if dumping should be performed, False otherwise
    """
    if not ATTENTION_DUMP:
        return False

    context = get_current_context()
    if context is None:
        return False

    return context.dump_enabled


def get_dump_directory() -> Optional[str]:
    """
    Get the current dump directory path.

    Returns:
        Dump directory path if context is available, None otherwise
    """
    context = get_current_context()
    if context is None:
        return None

    return _get_dump_directory(context)


def create_dump_metadata(additional_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Create metadata dictionary for dumped tensors.

    Args:
        additional_info: Optional additional metadata to include

    Returns:
        Metadata dictionary with context information
    """
    context = get_current_context()
    if context is None:
        return additional_info or {}

    metadata = {
        "run_id": context.run_id,
        "layer_step": context.layer_step,
        "layer_idx": context.layer_idx,
        "dp_rank": context.dp_rank,
        "dp_world_size": context.dp_world_size,
        "batch_id": context.batch_id,
        "timestamp": time.time(),
    }

    if additional_info:
        metadata.update(additional_info)

    return metadata


def dump_tensor_with_context(
    tensor: torch.Tensor,
    name: str,
    additional_metadata: Optional[Dict[str, Any]] = None
) -> bool:
    """
    Dump a tensor with current context information.

    Args:
        tensor: Tensor to dump
        name: Name for the tensor file
        additional_metadata: Optional additional metadata

    Returns:
        True if tensor was dumped successfully, False otherwise
    """
    if not should_dump_tensors():
        return False

    dump_dir = get_dump_directory()
    if dump_dir is None:
        return False

    try:
        # Create directory
        os.makedirs(dump_dir, exist_ok=True)

        # Save tensor
        tensor_path = os.path.join(dump_dir, f"{name}.pt")
        torch.save(tensor.detach().cpu(), tensor_path)

        # Save metadata
        metadata = create_dump_metadata(additional_metadata)
        metadata_path = os.path.join(dump_dir, f"{name}_metadata.json")

        import json
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        return True
    except Exception as e:
        logger.error("[ATTENTION_DUMP] Error dumping tensor %s: %s", name, e)
        return False


def dump_tensors_batch(
    tensors: Dict[str, torch.Tensor],
    additional_metadata: Optional[Dict[str, Any]] = None
) -> bool:
    """
    Dump multiple tensors with current context information.

    Args:
        tensors: Dictionary of tensor name -> tensor
        additional_metadata: Optional additional metadata

    Returns:
        True if all tensors were dumped successfully, False otherwise
    """
    if not should_dump_tensors():
        return False

    dump_dir = get_dump_directory()
    if dump_dir is None:
        return False

    try:
        # Create directory
        os.makedirs(dump_dir, exist_ok=True)

        # Save all tensors
        for name, tensor in tensors.items():
            if tensor is not None:
                tensor_path = os.path.join(dump_dir, f"{name}.pt")
                torch.save(tensor.detach().cpu(), tensor_path)

        # Save combined metadata
        metadata = create_dump_metadata(additional_metadata)
        metadata["tensor_names"] = list(tensors.keys())
        metadata["tensor_shapes"] = {name: list(tensor.shape) for name, tensor in tensors.items() if tensor is not None}

        metadata_path = os.path.join(dump_dir, "batch_metadata.json")

        import json
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        return True
    except Exception as e:
        logger.error("[ATTENTION_DUMP] Error dumping tensor batch: %s", e)
        return False


# ============================================================================
# Module Initialization
# ============================================================================

# Module-level initialization: Initialize run ID at module load time if dumping is enabled
if ATTENTION_DUMP:
    try:
        # Initialize the global run ID when the module loads
        _initialized_run_id = _get_global_run_id()
        logger.info(
            "[ATTENTION_DUMP] Dumping enabled. Run ID: %s, dump directory: %s/dump_%s/",
            _initialized_run_id,
            ATTENTION_DUMP_BASE_DIR,
            _initialized_run_id,
        )
    except Exception as e:
        logger.warning(
            "[ATTENTION_DUMP] Failed to initialize run directory at module load: %s; "
            "dumping may not work correctly in multi-process scenarios.",
            e,
        )
