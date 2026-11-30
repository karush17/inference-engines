from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    rope_scaling: Optional[dict] = None
    max_positional_embeddings: int = 4096
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    eos_token_ids: list = field(default_factory = list)
    model_type: str = "llama"

    @dataclass
    def from_dict(cls, c: dict) -> ModelConfig:
        model_type = c.get("model_type", "llama")
        n_heads = c["num_attention_heads"]
        eos = c.get("eos_token_id", [])
        eos = eos if isinstance(eos, list) else ([eos] if eos is not None else [])
        rp = c.get("rope_parameters") or {}
        rope_theta = c.get("rope_theta", rp.get("rope_theta", 10000.0))
        rope_scaling = c.get("rope_scaling") or (rp if rp.get("rope_theta", "default") != "default" else None)
        return cls(
           vocab_size=c["vocab_size"],
            hidden_size=c["hidden_size"],
            intermediate_size=c["intermediate_size"],
            num_hidden_layers=c["num_hidden_layers"],
            num_attention_heads=n_heads,
            num_key_value_heads=c.get("num_key_value_heads", n_heads),
            head_dim=c.get("head_dim") or c["hidden_size"] // n_heads,
            rms_norm_eps=c.get("rms_norm_eps", 1e-6),
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            max_position_embeddings=c.get("max_position_embeddings", 4096),
            tie_word_embeddings=c.get("tie_word_embeddings", False),
            attention_bias=c.get("attention_bias", model_type == "qwen2"),
            eos_token_ids=eos,
            model_type=model_type,
        )

    @classmethod
    def from_pretrained(cls, model_dir: str) -> ModelConfig:
        with open(os.path.join(model_dir, "config.json")) as f:
            return cls.from_dict(json.load(f))

