// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Fused CUDA kernel for create_page_lists_gpu.
// Replaces the PyTorch torch.compile version with a single kernel launch.
// Target: A100 (SM80), MLA with 128 Q heads.
//
// IMPORTANT: This kernel replicates the exact behavior of the PyTorch version,
// including that invalid pages (beyond num_pages) can be selected if their
// importance (typically 0) exceeds that of valid pages with negative importance.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <limits>
#include <vector>

namespace cpl {

// ============================================================
// Device helpers
// ============================================================

static constexpr int NUM_HEADS = 128;  // MLA Q heads
static constexpr int WARP_SIZE = 32;
static constexpr int NUM_WARPS = NUM_HEADS / WARP_SIZE;  // 4

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

// ============================================================
// Bitonic sort helpers  (descending keys, stable by ascending index)
// ============================================================

// Single compare-and-swap for bitonic sort.
// dir_asc=true → want ascending at this sub-sequence position (keys[i] <= keys[j])
// dir_asc=false → want descending at this sub-sequence position (keys[i] >= keys[j])
// Stability: for equal keys, lower page index always comes first (ascending order of index).
__device__ __forceinline__ void cas(float* keys, int* vals, int i, int j, bool dir_asc) {
    float ki = keys[i], kj = keys[j];
    int   vi = vals[i], vj = vals[j];

    // Determine if element at i should come before element at j in the FINAL
    // descending order: higher key first, ties broken by lower index first.
    // i_before_j_desc = true means (ki,vi) should appear before (kj,vj) in descending output.
    bool i_before_j_desc;
    if (ki != kj) {
        i_before_j_desc = ki > kj;
    } else {
        i_before_j_desc = vi < vj;  // stable: lower index first
    }

    // For ascending sub-sequence: i should have the "smaller" element.
    //   Swap if i currently has the "larger" element → swap if i_before_j_desc
    //   (because i_before_j_desc means i is "greater" in desc order = "smaller" position)
    // For descending sub-sequence: i should have the "larger" element.
    //   Swap if i currently has the "smaller" element → swap if !i_before_j_desc
    bool should_swap = dir_asc ? i_before_j_desc : !i_before_j_desc;

    if (should_swap) {
        keys[i] = kj; keys[j] = ki;
        vals[i] = vj; vals[j] = vi;
    }
}

// ============================================================
// Main kernel  –  one block per batch element, 128 threads
// ============================================================
template <int PADDED_PAGES>
__global__ void create_page_lists_kernel(
    const float* __restrict__ page_scores,   // [batch, NUM_HEADS, max_num_pages]
    const int*   __restrict__ b_seq_len,     // [batch]
    int*         __restrict__ page_lists,    // [batch, NUM_HEADS, max_num_pages]  output
    int*         __restrict__ page_counts,   // [batch, NUM_HEADS]                output
    int max_num_pages,
    int num_pages_to_select_from_count,  // ceil(key_top_count / page_size)
    int num_sink_pages_from_count,       // ceil(sink_top_count / page_size)
    int head_top_count,
    int page_size)
{
    const int b = blockIdx.x;
    const int h = threadIdx.x;   // 0..127

    // ---------- shared memory ----------
    __shared__ float sort_keys[PADDED_PAGES];
    __shared__ int   sort_vals[PADDED_PAGES];
    __shared__ uint8_t page_flags[PADDED_PAGES];   // 0=skip, 1=selected-nonsink, 2=sink/special
    __shared__ float head_scores_sh[NUM_HEADS];
    __shared__ float warp_sums[NUM_WARPS];

    // ---------- per-batch constants ----------
    const int seq_len   = b_seq_len[b];
    const int num_pages = (seq_len + page_size - 1) / page_size;

    // Match PyTorch: num_pages_to_select = min(num_pages_to_select_from_count, num_pages_per_batch)
    const int num_pages_to_select = min(num_pages_to_select_from_count, num_pages);
    const int num_special   = min(num_pages, 2);   // last 2 valid pages
    const int num_remaining_to_select = max(num_pages_to_select - num_special, 0);

    // Match PyTorch: num_sink_pages_total = min(num_sink_pages_from_count, num_pages_per_batch)
    const int num_sink_pages_total = min(num_sink_pages_from_count, num_pages);
    // num_remaining_sink = num_sink_pages_total (the PyTorch code assigns directly)
    const int actual_remaining_sink = min(num_sink_pages_total, num_remaining_to_select);

    // Base pointer into page_scores for this batch
    const float* scores_b = page_scores + (long long)b * NUM_HEADS * max_num_pages;

    // ================================================================
    // PHASE 1: Cooperative importance sum across 128 heads
    // ================================================================
    // Sum ALL max_num_pages pages (not just num_pages), matching PyTorch behavior.
    // Strategy: each of 128 threads handles a subset of pages.
    // For each assigned page, the thread reads ALL 128 heads' scores from
    // global memory and computes the sum independently. This avoids per-page
    // __syncthreads() at the cost of more global memory reads.
    // Memory: 128 heads * max_num_pages floats per batch → typically < 512 KB,
    // fits in L2 cache on A100 (40 MB).
    for (int p = h; p < max_num_pages; p += NUM_HEADS) {
        float total = 0.0f;
        for (int hh = 0; hh < NUM_HEADS; hh++) {
            total += scores_b[hh * max_num_pages + p];
        }
        sort_keys[p] = total;
        sort_vals[p] = p;
    }
    __syncthreads();

    // ================================================================
    // PHASE 2: Mark special pages & init padding
    // ================================================================
    // PyTorch behavior: special_mask covers last 2 VALID pages only,
    // masked by valid_mask. Invalid pages are NOT excluded from selection.
    for (int p = h; p < PADDED_PAGES; p += NUM_HEADS) {
        if (p < max_num_pages) {
            // Check if this is a special page (last 2 valid pages)
            bool is_special = (p < num_pages) &&
                              ((p == num_pages - 1) || (num_pages >= 2 && p == num_pages - 2));
            if (is_special) {
                page_flags[p] = 2;          // special → all heads
                sort_keys[p] = -INFINITY;   // exclude from importance ranking
            } else {
                page_flags[p] = 0;          // not yet selected
                // Keep sort_keys[p] as-is (importance value, possibly 0 for invalid)
            }
        } else {
            // Beyond max_num_pages: pure padding for bitonic sort
            page_flags[p] = 0;
            sort_keys[p] = -INFINITY;
            sort_vals[p] = p;
        }
    }
    __syncthreads();

    // ================================================================
    // PHASE 3: Bitonic sort (descending by importance, stable)
    // ================================================================
    for (int size = 2; size <= PADDED_PAGES; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int tid = h; tid < PADDED_PAGES / 2; tid += NUM_HEADS) {
                int block_id = tid / stride;
                int pos_in_block = tid % stride;
                int i = block_id * 2 * stride + pos_in_block;
                int j = i + stride;

                // For descending sort: direction alternates per block of size `size`
                bool dir = ((i / size) & 1) != 0;

                cas(sort_keys, sort_vals, i, j, dir);
            }
            __syncthreads();
        }
    }

    // After sort: sort_vals[0] is the most important non-special page,
    //             sort_vals[1] is second, etc.
    //             Special pages (with -inf keys) are at the end.

    // ================================================================
    // PHASE 4: Top-K selection + sink marking
    // ================================================================
    // Mark the top num_remaining_to_select pages in page_flags.
    // PyTorch also applies: selected_remaining_mask &= ~special_mask
    // Since special pages have sort_keys = -inf, they sort to the end
    // and won't appear in positions 0..num_remaining_to_select-1.
    for (int i = h; i < num_remaining_to_select; i += NUM_HEADS) {
        int page_id = sort_vals[i];
        page_flags[page_id] = 1;   // selected, non-sink
    }
    __syncthreads();

    // Among the selected non-special pages, mark the top actual_remaining_sink as sink.
    // The sort order already reflects importance, so positions 0..actual_remaining_sink-1
    // are the most important selected pages.
    for (int i = h; i < actual_remaining_sink; i += NUM_HEADS) {
        int page_id = sort_vals[i];
        page_flags[page_id] = 2;   // sink → all heads
    }
    __syncthreads();

    // ================================================================
    // PHASE 5: Per-thread output generation (each thread = one head)
    // ================================================================
    // Iterate over ALL max_num_pages (not just num_pages), because the PyTorch
    // version can select invalid pages and the output sort is by page ID.
    const long long out_base = (long long)b * NUM_HEADS * max_num_pages + (long long)h * max_num_pages;
    int write_count = 0;

    const bool skip_head_ranking = (head_top_count >= NUM_HEADS);

    for (int p = 0; p < max_num_pages; p++) {
        uint8_t flag = page_flags[p];
        bool include = false;

        if (flag == 2) {
            // Sink or special: include for ALL heads
            include = true;
        } else if (flag == 1) {
            // Selected non-sink: need head ranking
            if (skip_head_ranking) {
                include = true;
            } else {
                // Load per-head scores for page p into shared memory
                float my_score = scores_b[h * max_num_pages + p];
                head_scores_sh[h] = my_score;
                __syncthreads();

                // Count rank: how many heads have strictly higher score,
                // or same score with lower thread index (stable)
                int rank = 0;
                #pragma unroll
                for (int j = 0; j < NUM_HEADS; j++) {
                    float other = head_scores_sh[j];
                    if (other > my_score || (other == my_score && j < h)) {
                        rank++;
                    }
                }
                include = (rank < head_top_count);
                __syncthreads();   // protect head_scores_sh before next iteration
            }
        }
        // flag == 0: not selected, include stays false

        if (include) {
            page_lists[out_base + write_count] = p;
            write_count++;
        }
    }

    // Pad remaining positions with -1
    for (int i = write_count; i < max_num_pages; i++) {
        page_lists[out_base + i] = -1;
    }

    // Write page count
    page_counts[b * NUM_HEADS + h] = write_count;
}

// ============================================================
// Host-side launcher
// ============================================================

#define LAUNCH_KERNEL(PP)                                                       \
    create_page_lists_kernel<PP><<<grid, block, 0, stream>>>(                   \
        page_scores_ptr, b_seq_len_ptr, page_lists_ptr, page_counts_ptr,        \
        max_num_pages, num_pages_to_select, num_sink_pages,                     \
        head_top_count, page_size);

std::vector<torch::Tensor> create_page_lists_cuda(
    const torch::Tensor& page_scores,   // [batch, num_heads, max_num_pages]
    const torch::Tensor& b_seq_len,     // [batch]
    int64_t key_top_count,
    int64_t sink_top_count,
    int64_t head_top_count,
    int64_t page_size)
{
    // Validate inputs
    TORCH_CHECK(page_scores.is_cuda(), "page_scores must be on CUDA");
    TORCH_CHECK(b_seq_len.is_cuda(), "b_seq_len must be on CUDA");
    TORCH_CHECK(page_scores.dim() == 3, "page_scores must be 3D [batch, heads, pages]");
    TORCH_CHECK(b_seq_len.dim() == 1, "b_seq_len must be 1D [batch]");

    auto page_scores_c = page_scores.contiguous();
    auto b_seq_len_c = b_seq_len.to(torch::kInt32).contiguous();

    const int batch         = page_scores_c.size(0);
    const int num_heads     = page_scores_c.size(1);
    const int max_num_pages = page_scores_c.size(2);

    TORCH_CHECK(num_heads == NUM_HEADS,
        "Expected num_heads=128 (MLA), got ", num_heads);

    // Convert token counts to page counts
    const int num_pages_to_select = (int)((key_top_count + page_size - 1) / page_size);
    const int num_sink_pages      = (int)((sink_top_count + page_size - 1) / page_size);

    // Allocate outputs
    auto opts_int = torch::TensorOptions().dtype(torch::kInt32).device(page_scores.device());
    auto page_lists  = torch::full({batch, num_heads, max_num_pages}, -1, opts_int);
    auto page_counts = torch::zeros({batch, num_heads}, opts_int);

    // Raw pointers
    const float* page_scores_ptr = page_scores_c.data_ptr<float>();
    const int*   b_seq_len_ptr   = b_seq_len_c.data_ptr<int>();
    int*         page_lists_ptr  = page_lists.data_ptr<int>();
    int*         page_counts_ptr = page_counts.data_ptr<int>();

    // Determine PADDED_PAGES (next power of 2)
    int pp = 1;
    while (pp < max_num_pages) pp <<= 1;
    if (pp < 2) pp = 2;   // minimum 2 for bitonic sort

    dim3 grid(batch);
    dim3 block(NUM_HEADS);
    auto stream = at::cuda::getCurrentCUDAStream();

    // Dispatch by template parameter
    switch (pp) {
        case 2:    LAUNCH_KERNEL(2);    break;
        case 4:    LAUNCH_KERNEL(4);    break;
        case 8:    LAUNCH_KERNEL(8);    break;
        case 16:   LAUNCH_KERNEL(16);   break;
        case 32:   LAUNCH_KERNEL(32);   break;
        case 64:   LAUNCH_KERNEL(64);   break;
        case 128:  LAUNCH_KERNEL(128);  break;
        case 256:  LAUNCH_KERNEL(256);  break;
        case 512:  LAUNCH_KERNEL(512);  break;
        case 1024: LAUNCH_KERNEL(1024); break;
        case 2048: LAUNCH_KERNEL(2048); break;
        default:
            TORCH_CHECK(false, "max_num_pages too large (padded to ", pp,
                        "). Maximum supported: 2048");
    }

    return {page_lists, page_counts};
}

#undef LAUNCH_KERNEL

}  // namespace cpl
