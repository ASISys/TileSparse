# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="create_page_lists_ext",
    version="0.1.0",
    description="CUDA fused create_page_lists_gpu for sparse attention (A100, MLA 128 heads)",
    ext_modules=[
        CUDAExtension(
            name="create_page_lists_ext",
            sources=[
                "create_page_lists.cu",
                "bindings.cpp",
            ],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": [
                    "-O3",
                    "--use_fast_math",
                    "-gencode", "arch=compute_80,code=sm_80",
                    "-std=c++17",
                    "--expt-relaxed-constexpr",
                ],
            },
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
