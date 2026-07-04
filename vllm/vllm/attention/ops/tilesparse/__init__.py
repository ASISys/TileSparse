# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""TileSparse (TILESPARSE_MLA) sparse-attention implementation.

This package holds the accuracy-path sparse MLA decode implementation: page
digest / score estimation / tier-and-head selection (mask-based Core Attention),
the JSON-backed SparseConfig, and the AutoTuner. See the repository README for
how this relates to the standalone efficient kernel used for the latency
experiments.
"""
