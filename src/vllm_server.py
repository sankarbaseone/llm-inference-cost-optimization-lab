import argparse
import sys

# Try importing vLLM, handle failure gracefully for Windows users
try:
    from vllm import LLM, SamplingParams
    import uvicorn
    from fastapi import FastAPI, Request
    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False
    print("Warning: vLLM not installed or not supported on this OS (Windows).")

if VLLM_AVAILABLE:
    app = FastAPI()
    llm_engine = None

    @app.post("/generate")
    async def generate(request: Request):
        data = await request.json()
        prompt = data.get("prompt", "")
        max_tokens = data.get("max_tokens", 128)
        
        sampling_params = SamplingParams(max_tokens=max_tokens)
        
        outputs = llm_engine.generate([prompt], sampling_params)
        generated_text = outputs[0].outputs[0].text
        
        return {
            "text": generated_text,
            "latency": 0.0, # Placeholder, vLLM has internal metrics
            "metrics": "See vLLM logs"
        }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="facebook/opt-125m")
    args = parser.parse_args()
    
    if not VLLM_AVAILABLE:
        print("Error: Cannot start vLLM Server. vLLM is typically Linux-only.")
        print("Please use the Baseline HF server on Windows.")
        sys.exit(1)
    
    # Initialize vLLM (Offline)
    llm_engine = LLM(model=args.model)
    
    uvicorn.run(app, host="0.0.0.0", port=8002)
