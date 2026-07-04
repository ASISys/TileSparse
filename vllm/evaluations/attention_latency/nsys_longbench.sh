#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Run attention latency benchmark with Nsight Systems profiling
#
# This script profiles the benchmark execution and generates a report
# that can be viewed with Nsight Systems GUI.

set -e

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${SCRIPT_DIR}/.local/nsys_reports"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
REPORT_NAME="attention_benchmark_${TIMESTAMP}"

# NSys options
NSYS_OPTS=(
    # Output settings
    --output="${OUTPUT_DIR}/${REPORT_NAME}"
    --force-overwrite=true

    # Trace settings - comprehensive tracing
    --trace=cuda,nvtx,osrt,cublas,cudnn
    --cuda-memory-usage=true
    --nvtx-capture=nvtx

    # GPU metrics and utilization
    --gpu-metrics-device=7
    --gpu-metrics-frequency=10000  # Sample GPU metrics every 10ms
    --gpu-metrics-set=1            # Metric set 1: basic GPU utilization

    # Additional resource stats
    # --stats=true                   # Generate statistics report

    # Duration control (optional, comment out to profile entire run)
    # --duration=30
    # --delay=5
)

# Python script to run (default: run_benchmark.py)
PYTHON_SCRIPT="${1:-run_benchmark_sparse_longbench.py}"

# Create output directory
mkdir -p "${OUTPUT_DIR}"

echo "========================================================================"
echo "Nsight Systems Profiling - Attention Latency Benchmark"
echo "========================================================================"
echo "Script:        ${PYTHON_SCRIPT}"
echo "Report:        ${OUTPUT_DIR}/${REPORT_NAME}.nsys-rep"
echo "SQLite export: ${OUTPUT_DIR}/${REPORT_NAME}.sqlite"
echo ""
echo "Profiling Features:"
echo "  • CUDA API tracing (CUDA, cuBLAS, cuDNN)"
echo "  • NVTX range markers"
echo "  • GPU metrics (utilization, frequency, temperature)"
echo "  • CUDA memory usage tracking"
echo "  • CPU sampling (1kHz)"
echo "  • CPU context switch tracking"
echo "========================================================================"
echo

# Check if nsys is available
if ! command -v nsys &> /dev/null; then
    echo "ERROR: nsys command not found!"
    echo "Please install Nsight Systems or ensure it's in your PATH."
    echo "Download from: https://developer.nvidia.com/nsight-systems"
    exit 1
fi

# Check if Python script exists
if [[ ! -f "${SCRIPT_DIR}/${PYTHON_SCRIPT}" ]]; then
    echo "ERROR: Python script not found: ${PYTHON_SCRIPT}"
    echo "Available scripts:"
    ls -1 "${SCRIPT_DIR}"/*.py 2>/dev/null || echo "  (none)"
    exit 1
fi

# Run profiling
echo "Starting profiling..."
echo "Press Ctrl+C to stop early (if no duration limit set)"
echo

cd "${SCRIPT_DIR}"
nsys profile "${NSYS_OPTS[@]}" python3 "${PYTHON_SCRIPT}"

echo
echo "========================================================================"
echo "Profiling completed!"
echo "========================================================================"
echo "Report location: ${OUTPUT_DIR}/${REPORT_NAME}.nsys-rep"
