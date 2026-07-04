#!/usr/bin/env bash

# Create virtual environment
uv venv .venv --python 3.12.12 --seed
source .venv/bin/activate

# Python-only build + requirements.
# Pin the precompiled wheel to our upstream fork point. Without this, setup.py
# falls back to `git merge-base` against upstream main to locate the wheel on
# wheels.vllm.ai; this repo's history contains no upstream commits, so that
# lookup would silently resolve to a nightly wheel with a mismatched ABI
# (`import vllm._C` -> undefined symbol). The commit below is the vLLM upstream
# main commit this fork is based on (see the base snapshot commit).
export VLLM_PRECOMPILED_WHEEL_COMMIT=72506c98349d6bcd32b4e33eec7b5513453c1502
# Set the package version explicitly. vLLM derives its version from git tags via
# setuptools-scm, but this repository keeps all code in a vllm/ subdirectory
# whose parent holds the .git, so setuptools-scm refuses to detect a version
# ("a repository was found in a parent directory"). VLLM_VERSION_OVERRIDE is
# vLLM's own escape hatch (setup.py) and matches the precompiled wheel above.
export VLLM_VERSION_OVERRIDE=0.13.0
VLLM_USE_PRECOMPILED=1 pip install --editable .
uv pip install -r requirements/evaluations.txt
