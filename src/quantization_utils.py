import torch
from transformers import BitsAndBytesConfig

def get_bnb_config(mode="4bit"):
    """
    Returns a BitsAndBytesConfig based on the requested mode.
    
    Args:
        mode (str): "8bit" or "4bit".
        
    Returns:
        BitsAndBytesConfig or None
    """
    if mode == "8bit":
        return BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_threshold=6.0
        )
    elif mode == "4bit":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
    else:
        return None
