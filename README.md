# LLM Inference Cost Optimization Lab

This repository contains code and benchmarks for optimizing Large Language Model (LLM) inference costs. It explores different serving engines (HuggingFace, vLLM, TensorRT-LLM), quantization techniques, and batching strategies.

## Project Structure

- `docker/`: Dockerfiles for different inference environments (Linux).
- `configs/`: Configuration files for models and benchmarks.
- `src/`: Source code for servers, clients, and metrics.
- `scripts/`: Shell scripts to run benchmarks.
- `notebooks/`: Jupyter notebooks for analysis.
- `data/`: Sample data and benchmark results.
- `charts/`: Generated performance charts.

## Features

- **Baseline Server**: HuggingFace Transformers-based server (`src/baseline_hf_server.py`).
- **Quantization**: Support for 8-bit and 4-bit (NF4) quantization using `bitsandbytes`.
- **Benchmarking**: Async client providing Latency, Throughput (TPS), and Concurrency metrics (`src/client_benchmark.py`).
- **Analysis**: Jupyter Notebook for visualizing cost vs performance (`notebooks/analyze_results.ipynb`).
- **Cross-Platform**: Graceful fallbacks for Windows (vLLM is disabled on Windows).

## Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
*Note: On Windows, `vllm` and `tensorrt_llm` are not installed by default.*

### 2. Run the Server (Baseline)

**Standard FP16:**
```bash
python src/baseline_hf_server.py --model facebook/opt-125m --port 8001
```

**4-bit Quantization:**
```bash
python src/baseline_hf_server.py --model facebook/opt-125m --port 8001 --quantization 4bit
```

### 3. Run Benchmarks
In a separate terminal:
```bash
python src/client_benchmark.py --url http://localhost:8001 --concurrency 1 --model opt-125m-4bit
```

### 4. Analyze Results
1. Output is saved to `data/benchmark_results.csv`.
2. Open `notebooks/analyze_results.ipynb`.
3. Run all cells to generate charts for Latency distribution, Throughput, and Estimated Cost.
