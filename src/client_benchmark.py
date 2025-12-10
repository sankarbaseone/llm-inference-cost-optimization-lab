import asyncio
import aiohttp
import time
import argparse
import pandas as pd
import json
import logging
from metrics import MetricsLogger

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("BenchmarkClient")

async def send_request(session, url, prompt, max_tokens, model_name):
    start_time = time.time()
    try:
        async with session.post(url, json={"prompt": prompt, "max_tokens": max_tokens}) as response:
            result = await response.json()
            end_time = time.time()
            
            if response.status != 200:
                logger.error(f"Error: {result}")
                return None
                
            return {
                "latency": result['latency'],
                "input_tokens": result['input_tokens'],
                "output_tokens": result['output_tokens'],
                "status": "success"
            }
    except Exception as e:
        logger.error(f"Request failed: {e}")
        return None

async def run_benchmark(server_url, prompts_file, concurrency=1, model_name="unknown"):
    logger.info(f"Starting benchmark against {server_url} with concurrency {concurrency}")
    
    metrics_logger = MetricsLogger()
    
    with open(prompts_file, 'r') as f:
        prompts = [json.loads(line) for line in f]
    
    async with aiohttp.ClientSession() as session:
        # Simple semaphore logic for concurrency if needed, but gather runs all.
        # For strict concurrency control (e.g. max 5 in flight), use asyncio.Semaphore.
        
        sem = asyncio.Semaphore(concurrency)
        
        async def bound_send(p):
            async with sem:
                return await send_request(session, f"{server_url}/generate", p['prompt'], p.get('max_tokens', 128), model_name)

        tasks = []
        start_benchmark = time.time()
        for p in prompts:
            tasks.append(bound_send(p))
            
        results = await asyncio.gather(*tasks)
        total_duration = time.time() - start_benchmark
        
    valid_results = [r for r in results if r is not None]
    
    logger.info(f"Benchmark finished in {total_duration:.2f}s. Successful requests: {len(valid_results)}/{len(prompts)}")
    
    # Log to CSV
    for r in valid_results:
        metrics_logger.log(
            model=model_name,
            batch_size=1, # Client sends individual requests, batching happens at server (or not)
            concurrent_requests=concurrency,
            latency=r['latency'],
            input_tokens=r['input_tokens'],
            output_tokens=r['output_tokens']
        )
        
    print(f"Results logged to {metrics_logger.filename}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", type=str, default="http://localhost:8001")
    parser.add_argument("--prompts", type=str, default="data/prompts_sample.jsonl")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--model", type=str, default="baseline")
    args = parser.parse_args()
    
    asyncio.run(run_benchmark(args.url, args.prompts, args.concurrency, args.model))
