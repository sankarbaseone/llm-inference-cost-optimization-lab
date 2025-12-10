import csv
import os
import time

class MetricsLogger:
    def __init__(self, filename="data/benchmark_results.csv"):
        self.filename = filename
        self.fieldnames = [
            "timestamp", 
            "model", 
            "batch_size", 
            "concurrent_requests",
            "latency", 
            "input_tokens",
            "output_tokens",
            "tokens_per_second"
        ]
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(self.filename), exist_ok=True)
        
        if not os.path.exists(self.filename):
            with open(self.filename, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()

    def log(self, model, batch_size, concurrent_requests, latency, input_tokens, output_tokens):
        # Calculate tokens per second (output tokens / latency)
        # Note: This is a specific request TPS, not system global TPS
        tps = output_tokens / latency if latency > 0 else 0
        
        with open(self.filename, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow({
                "timestamp": time.time(),
                "model": model,
                "batch_size": batch_size,
                "concurrent_requests": concurrent_requests,
                "latency": latency,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "tokens_per_second": tps
            })
