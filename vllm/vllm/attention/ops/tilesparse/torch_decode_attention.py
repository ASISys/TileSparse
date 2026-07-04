"""
PyTorch-based implementation of _simplified_decode_grouped_att_m_fwd

This module provides a pure PyTorch implementation of the simplified attention
computation that was originally implemented using Triton operators. The implementation
maintains identical computational behavior and interface compatibility while using
only standard PyTorch operations.

Key Features:
- Three-step attention computation: Q·K^T, Softmax, Attention·V
- Grouped Query Attention (GQA/MQA/MLA) support
- Paged attention mechanism for memory efficiency
- Positional encoding handling (split head dimensions)
- Logit capping support
- Numerically stable softmax computation

This implementation is designed for:
- Portability across different hardware platforms
- Educational purposes and debugging
- Environments where Triton is not available
- Mathematical equivalence verification
"""

import torch
import torch.nn.functional as F
from typing import Optional
import math

from .torch_sparse_decode_attention import (
    create_sparsification_mask,
)


def _pytorch_retrieve_paged_kv_in_seqlen(
    kv_buffer: torch.Tensor,
    req_to_tokens: torch.Tensor,
    seq_lens: torch.Tensor,
    page_size: int,
    batch_idx: int,
) -> torch.Tensor:
    """
    Retrieve key or value vectors from paged cache for a specific batch.
    
    Args:
        kv_buffer: Paged KV cache [num_blocks, page_size, num_kv_heads, head_dim]
        req_to_tokens: Token mapping [batch_size, max_blocks_per_seq]
        seq_lens: Sequence lengths [batch_size]
        page_size: Page size for paged attention
        batch_idx: Batch index to retrieve
        
    Returns:
        torch.Tensor: Retrieved KV cache [seq_len, num_kv_heads, head_dim]
    """
    seq_len = int(seq_lens[batch_idx].item())
    if seq_len <= 0:
        return torch.empty(
            0, kv_buffer.shape[2], kv_buffer.shape[3],
            dtype=kv_buffer.dtype, device=kv_buffer.device
        )

    # Get block mapping for this batch
    block_mapping = req_to_tokens[batch_idx]
    num_blocks_needed = (seq_len + page_size - 1) // page_size

    # Collect tokens from all relevant blocks
    kv_tokens = []
    for block_idx in range(num_blocks_needed):
        if block_idx >= block_mapping.shape[0]:
            break

        block_id = int(block_mapping[block_idx].item())
        if block_id < 0:  # Invalid block
            break

        # Get block data
        block_data = kv_buffer[block_id]  # [page_size, num_kv_heads, head_dim]

        # Calculate tokens to take from this block
        tokens_in_block = min(page_size, seq_len - block_idx * page_size)
        block_tokens = block_data[:tokens_in_block]
        kv_tokens.append(block_tokens)

    if not kv_tokens:
        return torch.empty(
            0, kv_buffer.shape[2], kv_buffer.shape[3],
            dtype=kv_buffer.dtype, device=kv_buffer.device
        )

    # Concatenate all tokens
    return torch.cat(kv_tokens, dim=0)  # [seq_len, num_kv_heads, head_dim]


def _pytorch_qk_computation(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    req_to_tokens: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: float,
    page_size: int,
    logit_cap: float,
    kv_lora_rank: int,
    pe_dim: int,
) -> torch.Tensor:
    """
    PyTorch implementation of Q·K^T computation step.
    
    Computes raw attention scores by performing matrix multiplication between
    queries and keys, with support for paged attention, positional encoding,
    scaling, and logit capping.
    
    Args:
        q: Query tensor [batch, num_heads, head_dim]
        k_buffer: Key cache buffer [num_blocks, page_size, num_kv_heads, head_dim]
        req_to_tokens: Token mapping [batch, max_blocks_per_seq]
        seq_lens: Sequence lengths [batch]
        sm_scale: Attention scaling factor
        page_size: Page size for paged attention
        logit_cap: Logit capping value (0 to disable)
        kv_lora_rank: Main key dimension (before PE)
        pe_dim: Positional encoding dimension
        
    Returns:
        torch.Tensor: QK scores [batch, num_heads, max_seq_len]
    """
    batch_size, num_heads, head_dim = q.shape
    num_kv_heads = k_buffer.shape[2]
    max_seq_len: int = int(torch.max(seq_lens).item())

    # Initialize scores tensor
    qk_scores = torch.full(
        (batch_size, num_heads, max_seq_len),
        float('-inf'),
        dtype=torch.float32,
        device=q.device
    )

    # Split query into main and PE parts
    q_main = q[..., :kv_lora_rank]  # [batch, num_heads, kv_lora_rank]
    q_pe = q[..., kv_lora_rank:kv_lora_rank + pe_dim] if pe_dim > 0 else None  # [batch, num_heads, pe_dim]

    # Process each batch
    for batch_idx in range(batch_size):
        seq_len = int(seq_lens[batch_idx].item())
        if seq_len <= 0:
            continue

        # Retrieve keys for this batch
        k_cache = _pytorch_retrieve_paged_kv_in_seqlen(
            k_buffer, req_to_tokens, seq_lens, page_size, batch_idx
        )  # [seq_len, num_kv_heads, head_dim]

        if k_cache.numel() == 0:
            continue

        # Split keys into main and PE parts
        k_main = k_cache[..., :kv_lora_rank]  # [seq_len, num_kv_heads, kv_lora_rank]
        k_pe = k_cache[..., kv_lora_rank:kv_lora_rank + pe_dim] if pe_dim > 0 else None

        # Create sparsification mask if needed
        sparse_qk_mask = create_sparsification_mask(
            q_main[batch_idx],
            q_pe[batch_idx],
            k_main,
            k_pe,
        )

        # Compute Q·K^T for each head
        for head_idx in range(num_heads):
            # Determine which KV head to use (grouped attention)
            kv_head_idx = head_idx * num_kv_heads // num_heads

            # Main Q·K^T computation
            q_h = q_main[batch_idx, head_idx]  # [kv_lora_rank]
            k_h = k_main[:, kv_head_idx]  # [seq_len, kv_lora_rank]

            # Convert to float32 for computation to match Triton behavior
            scores = torch.matmul(q_h.float(), k_h.T.float())  # [seq_len]

            # Add PE contribution if present
            if pe_dim > 0 and q_pe is not None and k_pe is not None:
                q_pe_h = q_pe[batch_idx, head_idx]  # [pe_dim]
                k_pe_h = k_pe[:, kv_head_idx]  # [seq_len, pe_dim]
                pe_scores = torch.matmul(q_pe_h.float(), k_pe_h.T.float())  # [seq_len]
                scores += pe_scores

            # Apply scaling
            scores *= sm_scale

            # Apply logit capping if specified
            if logit_cap > 0:
                scores = logit_cap * torch.tanh(scores / logit_cap)

            # Store scores
            qk_scores[batch_idx, head_idx, :seq_len] = scores

        # Apply sparsification mask if needed
        if sparse_qk_mask is not None:
            qk_scores[batch_idx, :, :seq_len] += sparse_qk_mask[:, :seq_len]

    return qk_scores


def _pytorch_softmax_normalization(
    qk_scores: torch.Tensor,
    seq_lens: torch.Tensor,
) -> torch.Tensor:
    """
    PyTorch implementation of softmax normalization step.
    
    Applies numerically stable softmax to convert raw attention scores
    into normalized attention weights.
    
    Args:
        qk_scores: Raw QK scores [batch, num_heads, max_seq_len]
        seq_lens: Sequence lengths [batch]
        
    Returns:
        torch.Tensor: Attention weights [batch, num_heads, max_seq_len]
    """
    batch_size, num_heads, max_seq_len = qk_scores.shape
    attention_weights = torch.zeros_like(qk_scores)
    
    # Process each batch and head
    for batch_idx in range(batch_size):
        seq_len = int(seq_lens[batch_idx].item())
        if seq_len <= 0:
            continue
            
        for head_idx in range(num_heads):
            # Get valid scores for this sequence
            scores = qk_scores[batch_idx, head_idx, :seq_len]
            
            # Apply softmax (numerically stable)
            weights = F.softmax(scores, dim=0)
            
            # Store weights
            attention_weights[batch_idx, head_idx, :seq_len] = weights
    
    return attention_weights


def _pytorch_attention_value_multiplication(
    attention_weights: torch.Tensor,
    v_buffer: torch.Tensor,
    req_to_tokens: torch.Tensor,
    seq_lens: torch.Tensor,
    page_size: int,
) -> torch.Tensor:
    """
    PyTorch implementation of attention-value multiplication step.
    
    Multiplies attention weights by value vectors to produce the final
    attention output using paged value retrieval.
    
    Args:
        attention_weights: Attention weights [batch, num_heads, max_seq_len]
        v_buffer: Value cache buffer [num_blocks, page_size, num_kv_heads, head_dim]
        req_to_tokens: Token mapping [batch, max_blocks_per_seq]
        seq_lens: Sequence lengths [batch]
        page_size: Page size for paged attention
        
    Returns:
        torch.Tensor: Attention output [batch, num_heads, head_dim]
    """
    batch_size, num_heads, max_seq_len = attention_weights.shape
    num_kv_heads = v_buffer.shape[2]
    head_dim = v_buffer.shape[3]

    # Initialize output tensor
    output = torch.zeros(
        (batch_size, num_heads, head_dim),
        dtype=v_buffer.dtype,
        device=v_buffer.device
    )

    # Process each batch
    for batch_idx in range(batch_size):
        seq_len = int(seq_lens[batch_idx].item())
        if seq_len <= 0:
            continue

        # Retrieve values for this batch
        v_cache = _pytorch_retrieve_paged_kv_in_seqlen(
            v_buffer, req_to_tokens, seq_lens, page_size, batch_idx
        )  # [seq_len, num_kv_heads, head_dim]

        if v_cache.numel() == 0:
            continue

        # Compute attention output for each head
        for head_idx in range(num_heads):
            # Determine which KV head to use (grouped attention)
            kv_head_idx = head_idx * num_kv_heads // num_heads

            # Get attention weights and values
            weights = attention_weights[batch_idx, head_idx, :seq_len]  # [seq_len]
            values = v_cache[:, kv_head_idx, :]  # [seq_len, head_dim]

            # Compute weighted sum: output = sum(weights * values)
            # Ensure dtype compatibility
            weights = weights.to(values.dtype)
            output[batch_idx, head_idx] = torch.matmul(weights, values)

    return output


def _simplified_decode_grouped_att_m_fwd_pytorch(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    o: torch.Tensor,
    req_to_tokens: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: float,
    page_size: int,
    logit_cap: float,
) -> None:
    """
    PyTorch implementation of simplified step-by-step attention computation.

    This function implements attention in three explicit, separate steps:
    1. Compute Q·K^T attention scores
    2. Apply softmax normalization to get attention weights
    3. Multiply attention weights by values to get final output

    This PyTorch version maintains identical computational behavior to the
    original Triton implementation while using only standard PyTorch operations.

    Args:
        q: Query tensor [batch, num_heads, head_dim]
        k_buffer: Key cache buffer [num_blocks, page_size, num_kv_heads, head_dim]
        v_buffer: Value cache buffer [num_blocks, page_size, num_kv_heads, head_dim]
        o: Output tensor [batch, num_heads, head_dim] (modified in-place)
        req_to_tokens: Token mapping for paged attention [batch, max_blocks_per_seq]
        seq_lens: Sequence lengths per batch [batch]
        sm_scale: Attention scaling factor (1/sqrt(head_dim))
        page_size: Page size for paged attention
        logit_cap: Logit capping value (0 to disable)
    """
    # Determine head dimensions based on buffer shape
    head_dim = k_buffer.shape[-1]

    # For MLA, determine split between main dimension and PE dimension
    # Based on the Triton implementation logic
    if head_dim == 576:
        kv_lora_rank = 512
        pe_dim = 64
    elif head_dim == 288:
        kv_lora_rank = 256
        pe_dim = 32
    else:
        # For other dimensions, assume no PE split
        kv_lora_rank = head_dim
        pe_dim = 0

    # STEP 1: Compute Q·K^T attention scores
    qk_scores = _pytorch_qk_computation(
        q, k_buffer, req_to_tokens, seq_lens,
        sm_scale, page_size, logit_cap, kv_lora_rank, pe_dim
    )

    # STEP 2: Apply softmax normalization to get attention weights
    attention_weights = _pytorch_softmax_normalization(qk_scores, seq_lens)

    # STEP 3: Multiply attention weights by values to get final output
    output = _pytorch_attention_value_multiplication(
        attention_weights, v_buffer, req_to_tokens, seq_lens, page_size
    )

    # Copy result to output tensor (in-place modification)
    o.copy_(output)


def decode_attention_fwd_grouped_simplified_pytorch(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
    req_to_token: torch.Tensor,
    b_seq_len: torch.Tensor,
    attn_logits: torch.Tensor,  # Unused in simplified version
    num_kv_splits: int,  # Unused in simplified version
    sm_scale: float,
    page_size: int,
    logit_cap: float = 0.0,
) -> None:
    """
    PyTorch implementation of simplified Grouped Query Attention forward pass.

    This function provides a step-by-step implementation of attention computation
    that explicitly separates the three main operations:
    1. Query-Key dot product computation
    2. Softmax normalization
    3. Attention-Value multiplication

    This implementation maintains the same interface as the original Triton version
    for drop-in compatibility while using pure PyTorch operations.

    Args:
        q: Query tensor [batch, num_heads, head_dim]
        k_buffer: Key cache buffer [num_blocks, page_size, num_kv_heads, head_dim]
        v_buffer: Value cache buffer [num_blocks, page_size, num_kv_heads, head_dim]
        o: Output tensor [batch, num_heads, head_dim]
        lse: Log-sum-exp tensor [batch, num_heads] (unused in simplified version)
        req_to_token: Token mapping for paged attention
        b_seq_len: Sequence lengths per batch
        attn_logits: Attention logits buffer (unused in simplified version)
        num_kv_splits: Number of KV splits (unused in simplified version)
        sm_scale: Attention scaling factor (1/sqrt(head_dim))
        page_size: Page size for paged attention
        logit_cap: Logit capping value (0 to disable)

    Note:
        The lse, attn_logits and num_kv_splits parameters are kept for interface
        compatibility but are not used in the simplified implementation.
    """
    # Use simplified step-by-step implementation
    _simplified_decode_grouped_att_m_fwd_pytorch(
        q, k_buffer, v_buffer, o, req_to_token, b_seq_len,
        sm_scale, page_size, logit_cap
    )
