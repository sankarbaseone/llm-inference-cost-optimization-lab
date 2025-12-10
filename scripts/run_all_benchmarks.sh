#!/bin/bash
set -e

echo "=== Running Baseline ==="
bash scripts/run_baseline.sh

echo "=== Running vLLM ==="
bash scripts/run_vllm.sh

echo "=== Running TensorRT ==="
bash scripts/run_tensorrt.sh

echo "All benchmarks complete."
