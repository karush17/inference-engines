import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"  # or meta-llama/Llama-3.2-1B, TinyLlama/TinyLlama-1.1B-Chat-v1.0


def resolve_model(name_or_path: str) -> str:
    """Local dir, or download only config/tokenizer/safetensors from the HF hub."""
    if os.path.isdir(name_or_path):
        return name_or_path
    from huggingface_hub import snapshot_download
    return snapshot_download(name_or_path, allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model"])


def device_dtype():
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    return "cpu", torch.float32


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


PROMPTS = [
    "The capital of France is",
    "Write a haiku about GPUs:",
    "def fibonacci(n):",
    "Explain KV caching in one sentence.",
    "Translate to French: I like cheese.",
    "1, 1, 2, 3, 5, 8,",
    "Q: What is 17 * 23?\nA:",
    "Once upon a time",
]