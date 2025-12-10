import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import time
from flask import Flask, request, jsonify
import logging
from quantization_utils import get_bnb_config

# Configure Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("HFServer")

app = Flask(__name__)

model = None
tokenizer = None
device = "cuda" if torch.cuda.is_available() else "cpu"

def load_model(model_name, quantization=None):
    global model, tokenizer, device
    logger.info(f"Loading model: {model_name} on {device} with quantization={quantization}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Use quantization utils
    bnb_config = get_bnb_config(quantization)
    
    kwargs = {"device_map": "auto"}
    if bnb_config:
        kwargs["quantization_config"] = bnb_config
    else:
        # Fallback to standard FP16 if on CUDA and no quantization
        if device == "cuda":
            kwargs["torch_dtype"] = torch.float16
    
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        logger.info("Model loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise e

@app.route('/generate', methods=['POST'])
def generate():
    data = request.json
    prompt = data.get("prompt", "")
    max_tokens = data.get("max_tokens", 128)
    
    if not prompt:
        return jsonify({"error": "No prompt provided"}), 400

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_length = inputs.input_ids.shape[1]
    
    start_time = time.time()
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=max_tokens)
    end_time = time.time()
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    latency = end_time - start_time
    output_length = outputs.shape[1]
    new_tokens = output_length - input_length
    
    logger.info(f"Generated {new_tokens} tokens in {latency:.4f}s")
    
    return jsonify({
        "text": generated_text,
        "latency": latency,
        "input_tokens": input_length,
        "output_tokens": new_tokens
    })

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="facebook/opt-125m")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--quantization", type=str, default=None, choices=["8bit", "4bit"], help="Load in 8bit or 4bit")
    args = parser.parse_args()
    
    load_model(args.model, args.quantization)
    
    # Warmup
    logger.info("Running warmup...")
    try:
        dummy_input = tokenizer("Hello", return_tensors="pt").to(model.device)
        model.generate(**dummy_input, max_new_tokens=10)
        logger.info("Warmup done.")
    except Exception as e:
        logger.warning(f"Warmup failed (normal for some quantized models on CPU): {e}")

    app.run(host="0.0.0.0", port=args.port)
