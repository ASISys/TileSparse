# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Correctness and performance test: compare CUDA create_page_lists_gpu vs PyTorch reference.

Usage (run from the cuda_ext/ directory):
    python test_correctness.py
"""

import importlib.util
import os
import sys
import time

import torch

# Direct import of pre_attn.py to avoid circular imports through attention_ops/__init__.py
_this_dir = os.path.dirname(os.path.abspath(__file__))
_pre_attn_path = os.path.join(_this_dir, "..", "pre_attn.py")
_spec = importlib.util.spec_from_file_location("pre_attn", _pre_attn_path)
_pre_attn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pre_attn)
create_page_lists_gpu_pytorch = _pre_attn.create_page_lists_gpu

# Import CUDA extension (pre-built .so must be in this directory)
import create_page_lists_ext as _ext


def create_page_lists_gpu_cuda(page_scores, b_seq_len, key_top_count, critical_top_count,
                                ambient_head_count, page_size):
    results = _ext.create_page_lists(
        page_scores.float().contiguous(), b_seq_len,
        int(key_top_count), int(critical_top_count), int(ambient_head_count), int(page_size),
    )
    return results[0], results[1]


def run_test(batch_size, num_heads, max_num_pages, page_size, key_top_count,
             critical_top_count, ambient_head_count, seq_len=None, seed=42, label=""):
    """Run one correctness test case."""
    torch.manual_seed(seed)
    device = "cuda"

    page_scores = torch.randn(batch_size, num_heads, max_num_pages, device=device, dtype=torch.float32)

    if seq_len is None:
        max_seq = max_num_pages * page_size
        b_seq_len = torch.randint(1, max_seq + 1, (batch_size,), device=device, dtype=torch.int32)
    else:
        b_seq_len = torch.full((batch_size,), seq_len, device=device, dtype=torch.int32)

    # Mask out scores for invalid pages
    for i in range(batch_size):
        sl = b_seq_len[i].item()
        np_valid = (sl + page_size - 1) // page_size
        if np_valid < max_num_pages:
            page_scores[i, :, np_valid:] = 0.0

    pl_ref, pc_ref = create_page_lists_gpu_pytorch(
        page_scores, b_seq_len, key_top_count, critical_top_count, ambient_head_count, page_size)
    torch.cuda.synchronize()

    pl_cuda, pc_cuda = create_page_lists_gpu_cuda(
        page_scores, b_seq_len, key_top_count, critical_top_count, ambient_head_count, page_size)
    torch.cuda.synchronize()

    counts_match = torch.equal(pc_ref, pc_cuda)
    lists_match = torch.equal(pl_ref, pl_cuda)
    ok = counts_match and lists_match
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {label}")

    if not ok:
        if not counts_match:
            diff = (pc_ref != pc_cuda).nonzero()[0]
            b, h = diff[0].item(), diff[1].item()
            print(f"    page_counts diff at [b={b},h={h}]: ref={pc_ref[b, h].item()}, cuda={pc_cuda[b, h].item()}")
        if not lists_match:
            diff = (pl_ref != pl_cuda).nonzero()[0]
            b, h = diff[0].item(), diff[1].item()
            rv = [x for x in pl_ref[b, h].cpu().tolist() if x >= 0]
            cv = [x for x in pl_cuda[b, h].cpu().tolist() if x >= 0]
            print(f"    ref  ({len(rv)}): {rv[:25]}{'...' if len(rv) > 25 else ''}")
            print(f"    cuda ({len(cv)}): {cv[:25]}{'...' if len(cv) > 25 else ''}")

    return ok


def benchmark(label, batch_size, num_heads, max_num_pages, page_size, key_top_count,
              critical_top_count, ambient_head_count, seq_len, warmup=20, repeat=200):
    """Benchmark both implementations."""
    device = "cuda"
    torch.manual_seed(42)

    page_scores = torch.randn(batch_size, num_heads, max_num_pages, device=device, dtype=torch.float32)
    b_seq_len = torch.full((batch_size,), seq_len, device=device, dtype=torch.int32)

    for _ in range(warmup):
        create_page_lists_gpu_pytorch(page_scores, b_seq_len, key_top_count, critical_top_count, ambient_head_count, page_size)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeat):
        create_page_lists_gpu_pytorch(page_scores, b_seq_len, key_top_count, critical_top_count, ambient_head_count, page_size)
    torch.cuda.synchronize()
    pt_us = (time.perf_counter() - t0) / repeat * 1e6

    for _ in range(warmup):
        create_page_lists_gpu_cuda(page_scores, b_seq_len, key_top_count, critical_top_count, ambient_head_count, page_size)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeat):
        create_page_lists_gpu_cuda(page_scores, b_seq_len, key_top_count, critical_top_count, ambient_head_count, page_size)
    torch.cuda.synchronize()
    cu_us = (time.perf_counter() - t0) / repeat * 1e6

    speedup = pt_us / cu_us if cu_us > 0 else float("inf")
    print(f"  {label}: PyTorch={pt_us:.0f}us  CUDA={cu_us:.0f}us  speedup={speedup:.1f}x")


def main():
    print("=" * 60)
    print("Correctness Tests")
    print("=" * 60)

    all_pass = True

    # Fixed seq len tests
    all_pass &= run_test(10, 128, 293, 32, 791, 128, 80, 9371, label="longbench-typical")
    all_pass &= run_test(10, 128, 512, 32, 1440, 256, 80, 16384, label="ruler-typical")
    all_pass &= run_test(10, 128, 293, 32, 791, 791, 128, 9371, label="k-only (no head pruning)")
    all_pass &= run_test(1, 128, 64, 16, 256, 64, 80, 1024, label="single-batch")
    all_pass &= run_test(1, 128, 4, 16, 32, 16, 80, 50, label="small-edge")
    all_pass &= run_test(2, 128, 4, 16, 16, 16, 128, 10, label="single-page")
    all_pass &= run_test(60, 128, 293, 32, 791, 128, 80, 9371, label="large-batch")
    all_pass &= run_test(4, 128, 1024, 32, 4096, 512, 80, 32768, label="large-pages")

    # Variable seq lengths with multiple seeds
    for seed in [0, 7, 42, 99, 123, 2024]:
        all_pass &= run_test(8, 128, 256, 32, 1024, 128, 80, seq_len=None, seed=seed,
                             label=f"var-seqlen seed={seed}")

    print()
    if all_pass:
        print("All correctness tests PASSED!")
    else:
        print("Some tests FAILED!")
        sys.exit(1)

    print()
    print("=" * 60)
    print("Performance Benchmark")
    print("=" * 60)

    benchmark("longbench  b=10  p=293 ", 10, 128, 293, 32, 791, 128, 80, 9371)
    benchmark("ruler      b=10  p=512 ", 10, 128, 512, 32, 1440, 256, 80, 16384)
    benchmark("large-page b=10  p=1024", 10, 128, 1024, 32, 4096, 512, 80, 32768)
    benchmark("large-bat  b=60  p=293 ", 60, 128, 293, 32, 791, 128, 80, 9371)
    benchmark("k-only     b=10  p=293 ", 10, 128, 293, 32, 791, 791, 128, 9371)
    benchmark("small      b=1   p=64  ", 1, 128, 64, 16, 256, 64, 80, 1024)


if __name__ == "__main__":
    main()
