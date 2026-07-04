#!/usr/bin/env python3
"""
Test script to validate the simplified attention implementation.

This script tests that:
1. The simplified implementation can be enabled/disabled
2. Both implementations produce similar results
3. The interface remains compatible
"""

import torch
import sys
import os

# Add the vllm directory to the path (adjust for new location in tests/mla_attn/)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))


def test_output_equivalence():
    """Test that both implementations produce equivalent results."""
    try:
        from vllm.attention.ops.tilesparse_decode import (
            decode_attention_fwd,
            set_plain_attention_mode
        )
        from vllm.utils import cdiv

        # Set up test parameters for MLA (Multi-head Latent Attention) scenario
        # MLA uses multiple query heads (H_Q) with a single key-value head (H_KV=1)
        B, L, H_Q, H_KV, D_QK, D_V = 1, 32, 8, 1, 64, 64
        CACHE_SIZE, PAGE_SIZE = 512, 8

        dtype = torch.bfloat16
        device = "cuda" if torch.cuda.is_available() else "cpu"

        if device == "cpu":
            print("⚠ CUDA not available, skipping output equivalence test")
            return True

        seq_len = L
        sm_scale = 1.0 / (D_QK**0.5)
        num_kv_splits = 2

        # Create test tensors
        torch.manual_seed(42)  # For reproducible results

        num_pages_per_batch = cdiv(seq_len, PAGE_SIZE)
        req_to_page = torch.randint(0, CACHE_SIZE // PAGE_SIZE, (B, num_pages_per_batch, 1), device=device)
        req_to_token = req_to_page * PAGE_SIZE
        req_to_token = req_to_token.expand(B, num_pages_per_batch, PAGE_SIZE)
        req_to_token = req_to_token + torch.arange(PAGE_SIZE, device=device).view(1, 1, -1)
        req_to_token = req_to_token.view(B, -1)
        req_to_token = req_to_token[:, :seq_len].contiguous()

        q = torch.randn(B, H_Q, D_QK, dtype=dtype, device=device)
        k_buffer = torch.randn(CACHE_SIZE // PAGE_SIZE, PAGE_SIZE, H_KV, D_QK, dtype=dtype, device=device)
        v_buffer = torch.randn(CACHE_SIZE // PAGE_SIZE, PAGE_SIZE, H_KV, D_V, dtype=dtype, device=device)
        b_seq_len = torch.full((B,), seq_len, device=device)
        attn_logits = torch.empty((B, H_Q, num_kv_splits, D_V + 1), dtype=torch.float32, device=device)

        # Test optimized implementation
        set_plain_attention_mode(False)
        o_optimized = torch.zeros(B, H_Q, D_V, dtype=dtype, device=device)
        decode_attention_fwd(
            q, k_buffer, v_buffer, o_optimized, req_to_page, b_seq_len,
            attn_logits, num_kv_splits, sm_scale, PAGE_SIZE
        )

        # Test simplified implementation
        set_plain_attention_mode(True)
        o_simplified = torch.zeros(B, H_Q, D_V, dtype=dtype, device=device)
        decode_attention_fwd(
            q, k_buffer, v_buffer, o_simplified, req_to_page, b_seq_len,
            attn_logits, num_kv_splits, sm_scale, PAGE_SIZE
        )

        # Reset to optimized mode
        set_plain_attention_mode(False)

        # Compare outputs
        max_diff = torch.max(torch.abs(o_optimized - o_simplified)).item()
        relative_diff = max_diff / (torch.max(torch.abs(o_optimized)).item() + 1e-8)

        print(f"✓ Max absolute difference: {max_diff:.6f}")
        print(f"✓ Max relative difference: {relative_diff:.6f}")

        # Allow for some numerical differences due to different computation order
        if max_diff < 1e-2 and relative_diff < 1e-2:
            print("✓ Output equivalence test passed")
            return True
        else:
            print(f"✗ Output equivalence test failed: differences too large")
            return False

    except Exception as e:
        print(f"✗ Output equivalence test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_mla_configurations():
    """Test various MLA (Multi-head Latent Attention) configurations."""
    try:
        from vllm.attention.ops.tilesparse_decode import (
            decode_attention_fwd,
            set_plain_attention_mode
        )
        from vllm.utils import cdiv

        device = "cuda" if torch.cuda.is_available() else "cpu"

        if device == "cpu":
            print("⚠ CUDA not available, skipping MLA configuration test")
            return True

        # Test various MLA configurations: H_KV=1 with different H_Q values
        mla_configs = [
            (8, 1),   # 8 query heads, 1 key-value head
            (16, 1),  # 16 query heads, 1 key-value head
            (32, 1),  # 32 query heads, 1 key-value head
        ]

        dtype = torch.bfloat16
        B, L, D_QK, D_V = 2, 64, 128, 128
        CACHE_SIZE, PAGE_SIZE = 1024, 16

        for H_Q, H_KV in mla_configs:
            print(f"  Testing MLA config: H_Q={H_Q}, H_KV={H_KV}")

            seq_len = L
            sm_scale = 1.0 / (D_QK**0.5)
            num_kv_splits = 4

            # Create test tensors
            torch.manual_seed(42)  # For reproducible results

            num_pages_per_batch = cdiv(seq_len, PAGE_SIZE)
            req_to_page = torch.randint(0, CACHE_SIZE // PAGE_SIZE, (B, num_pages_per_batch, 1), device=device)
            req_to_token = req_to_page * PAGE_SIZE
            req_to_token = req_to_token.expand(B, num_pages_per_batch, PAGE_SIZE)
            req_to_token = req_to_token + torch.arange(PAGE_SIZE, device=device).view(1, 1, -1)
            req_to_token = req_to_token.view(B, -1)
            req_to_token = req_to_token[:, :seq_len].contiguous()

            q = torch.randn(B, H_Q, D_QK, dtype=dtype, device=device)
            k_buffer = torch.randn(CACHE_SIZE // PAGE_SIZE, PAGE_SIZE, H_KV, D_QK, dtype=dtype, device=device)
            v_buffer = torch.randn(CACHE_SIZE // PAGE_SIZE, PAGE_SIZE, H_KV, D_V, dtype=dtype, device=device)
            b_seq_len = torch.full((B,), seq_len, device=device)
            attn_logits = torch.empty((B, H_Q, num_kv_splits, D_V + 1), dtype=torch.float32, device=device)

            # Test optimized implementation
            set_plain_attention_mode(False)
            o_optimized = torch.zeros(B, H_Q, D_V, dtype=dtype, device=device)
            decode_attention_fwd(
                q, k_buffer, v_buffer, o_optimized, req_to_page, b_seq_len,
                attn_logits, num_kv_splits, sm_scale, PAGE_SIZE
            )

            # Test simplified implementation
            set_plain_attention_mode(True)
            o_simplified = torch.zeros(B, H_Q, D_V, dtype=dtype, device=device)
            decode_attention_fwd(
                q, k_buffer, v_buffer, o_simplified, req_to_page, b_seq_len,
                attn_logits, num_kv_splits, sm_scale, PAGE_SIZE
            )

            # Compare outputs
            max_diff = torch.max(torch.abs(o_optimized - o_simplified)).item()
            relative_diff = max_diff / (torch.max(torch.abs(o_optimized)).item() + 1e-8)

            # Allow for some numerical differences due to different computation order
            # For BFloat16, set relative tolerance to 1e-2.
            if max_diff >= 1e-2 or relative_diff >= 1e-2:
                print(f"    ✗ MLA config H_Q={H_Q}, H_KV={H_KV} failed: max_diff={max_diff:.6f}, rel_diff={relative_diff:.6f}")
                return False
            else:
                print(f"    ✓ MLA config H_Q={H_Q}, H_KV={H_KV} passed: max_diff={max_diff:.6f}, rel_diff={relative_diff:.6f}")

        # Reset to optimized mode
        set_plain_attention_mode(False)

        print("✓ All MLA configuration tests passed")
        return True

    except Exception as e:
        print(f"✗ MLA configuration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests."""
    print("Testing Simplified Attention Implementation")
    print("=" * 50)

    tests = [
        ("Output Equivalence", test_output_equivalence),
        ("MLA Configurations", test_mla_configurations),
    ]

    passed = 0
    total = len(tests)

    for test_name, test_func in tests:
        print(f"\nRunning {test_name} test...")
        if test_func():
            passed += 1
        else:
            print(f"Test {test_name} failed!")

    print(f"\n{'='*50}")
    print(f"Test Results: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 All tests passed!")
        return 0
    else:
        print("❌ Some tests failed!")
        return 1

if __name__ == "__main__":
    sys.exit(main())
