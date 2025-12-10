#!/bin/bash
set -e

MODEL="facebook/opt-125m"
PORT=8002

echo "Starting vLLM Server..."
python src/vllm_server.py --model $MODEL &
SERVER_PID=$!

echo "Waiting for server to start..."
sleep 20

echo "Running Benchmark..."
python src/client_benchmark.py --url http://localhost:$PORT --prompts data/prompts_sample.jsonl

echo "Stopping Server..."
kill $SERVER_PID
echo "Done."
