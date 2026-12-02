from __future__ import annotations

import glob
import math
import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from config import ModelConfig


def masked_attention(q, k, v, mask, scale):
    n_rep = q.shape[2] // k.shape[2]
    if n_rep > 1:
        k = k.repeat_interleave(n_rep, dim = 2)
        v = v.repeat_interleave(n_rep, dim = 2)
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask = mask, scale = scale
    )
    return out.transpose(1, 2)

def _rope_inv_freq(cfg: ModelConfig) -> torch.Tensor:
    d = cfg.head_dim
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, d, 2, dtype = torch.float64) / d))
    rs = cfg.rope_scaling or {}
    rtype = rs.get("rope_type", rs.get("type"))
    if rtype == "llama3":
        factor = rs["factor"]
        lo, hi = rs["low_freq_factor"], rs["high_freq_factor"]
        old_ctx = rs["original_max_position_embeddings"]
        lo_wl, hi_wl = old_ctx / lo, old_ctx / hi
        wl = 2 * math.pi / inv_freq
        scaled = torch.where(wl > lo_wl, inv_freq / factor, inv_freq)
        smooth = (old_ctx / wl - lo) / (hi - lo)
        smoothed = (1 - smooth) * scaled / factor + smooth * scaled
        medium = (wl >= hi_wl) & (wl <= lo_wl)
        inv_freq = torch.where(medium, smoothed, scaled)
    elif rtype == "linear":
        inv_freq = inv_freq / rs["factor"]
    elif rtype not in (None, "default"):
        raise NotImplementedError(f"rope scaling {rtype}")
    return inv_freq.float()

def _rotate_half(x):
    x1, x2 = x.chunk(2, dim = -1)
    return torch.cat((-x2, x1), dim = -1)

class Rotary(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.register_buffer("inv_freq", _rope_inv_freq(cfg), persistent = False)

    def forward(self, positions):
        freqs = positions.float()[..., None] * self.inv_freq
        emb = torch.cat([freqs, freqs], dim = -1)
        return emb.cos()[:, :, None, :], emb.sin()[:, :, None, :]


def apply_rope(x, cos, sin):
    return (x.float() * cos + _rotate_half(x.float()) * sin).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdims = True) + self.eps)
        return self.weight * x.to(dtype)

class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.nh, self.nkv, self.hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        b = cfg.attention_bias
        self.q_proj = nn.Linear(cfg.hidden_size, self.nh * self.hd, bias = b)
        self.k_proj = nn.Linear(cfg.hidden_size, self.nkv * self.hd, bias = b)
        self.v_proj = nn.Linear(cfg.hidden_size, self.nkv * self.hd, bias = b)
        self.o_proj = nn.Linear(cfg.hidden_size, self.nh * self.hd, bias = b)

    def forward(self, x, cos, sin, backend):
        b, s, _ = x.shape
        q = self.q_proj(x).view(b, s, self.nh, self.hd)
        k = self.k_proj(x).view(b, s, self.nkv, self.hd)
        v = self.v_proj(x).view(b, s, self.nkv, self.hd)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        out = backend.attend(self.layer_idx, q, k, v)
        return self.o_proj(out.reshape(b, s, -1))

class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias = False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias = False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias = False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig, i: int):
        super().__init__()
        self.self_attn = Attention(cfg, i)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, x, cos, sin, backend):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, backend)
        return x + self.mlp(self.post_attention_layernorm(x))


class Backbone(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

class CausalLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.config = cfg
        self.model = Backbone(cfg)
        self.rotary = Rotary(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias = False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    @torch.inference_mode()
    def forward(self, input_ids, positions, backend, last_idx: Optional[torch.Tensor] = None):
        x = self.model.embed_tokens(input_ids)
        cos, sin = self.rotary(positions)
        for layer in self.model.layers:
            x = layer(x, cos, sin, backend)
        if last_idx is not None:
            x = x[torch.arange(x.shape[0], device = x.device), last_idx]
        return self.lm_head(self.model.norm(x))

    @classmethod
    def from_pretrained(cls, model_dir: str, dtype = torch.bfloat16, device = "cpu"):
        cfg = ModelConfig.from_pretrained(model_dir)
        with torch.device("meta"):
            model = cls(cfg)
        model = model.to_empty(device = device).to(dtype)
        model.requires_grad_(False)
        if cfg.tie_word_embeddings:
            model.lm_head.weight = model.model.embed_tokens.weight
        model.rotary.inv_freq = _rope_inv_freq(cfg).to(device)

        params = dict(model.named_parameters())
        loaded = set()
        files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
        if not files:
            return FileNotFoundError(f"no *.safetensors in {model_dir}.")
        for f in files:
            with safe_open(f, framework = "pt", device = str(device)) as st:
                for name in st.keys():
                    if name not in params:
                        continue
                    elif torch.no_grad():
                        params[name].copy_(st.get_tensor(name).to(dtype))
                    loaded.add(name)
        missing = set(params) - loaded
        if cfg.tie_word_embeddings:
            missing.discard("lm_head.weight")
        if missing:
            raise ValueError(f"weights mising from checkpoint: {sorted(missing)}")
        return model.eval()




