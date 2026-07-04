// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <torch/extension.h>
#include <vector>

namespace cpl {
std::vector<torch::Tensor> create_page_lists_cuda(
    const torch::Tensor& page_scores,
    const torch::Tensor& b_seq_len,
    int64_t key_top_count,
    int64_t sink_top_count,
    int64_t head_top_count,
    int64_t page_size);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("create_page_lists", &cpl::create_page_lists_cuda,
          "CUDA fused create_page_lists_gpu (A100, MLA 128 heads)",
          py::arg("page_scores"),
          py::arg("b_seq_len"),
          py::arg("key_top_count"),
          py::arg("sink_top_count"),
          py::arg("head_top_count"),
          py::arg("page_size"));
}
