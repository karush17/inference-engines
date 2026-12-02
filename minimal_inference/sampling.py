from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional

import torch

@dataclass
class SamplingParams:
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    max_tokens: int = 64
    seed: Optional[int] = None
    stop: Optional[List[str]] = None
    stop_token_ids: Optional[List[int]] = None
    ignore_eos: bool = False


def apply_repetition_penalty(logits, token_lists: List[List[int]], penalties: torch.Tensor):
    if bool((penalties == 1.0).all()):
        return logits
    b, v = logits.shape
    seen = torch.zeros(b, v, dtype = torch.bool, device = logits.device)
    for b, toks in enumerate(token_lists):
        if toks:
            seen[b, torch.Tensor(toks, device = logits.device)]= True
    p = penalties[:, None]
    penalized = torch.where(logits > 0, logits / p, logits * p)
    return torch.where(seen, penalized, logits)

def sample(logits: torch.Tensor, params: List[SamplingParams], generators: List[Optional[torch.Generator]], token_lists: List[List[int]]) -> List[int]:
    dev = logits.device
    b, v = logits.shape
    temps = torch.Tensor([p.temperature for p in params], device = dev)
    top_k = torch.Tensor([p.top_k if p.top_k > 0 else v for p in params], device = dev)
    top_p = torch.Tensor([p.top_p for p in params], device = dev)
    pens = torch.Tensor([p.repetition_penalty for p in params], device = dev)

    logits = apply_repetition_penalty(logits, token_lists, pens)
    greedy_toks = logits.argmax(-1)
    greedy = temps <= 0
    if bool(greedy.all()):
        return greedy_toks.tolist()

    logits = logits / torch.where(greedy, 1.0, temps)[:, None]
    sorted_logits, sorted_idx = logits.sort(-1, descending = True)
    rank = torch.arange(v, device = dev)[None, :]
    sorted_logits = sorted_logits.masked_fill(rank >= top_k[:, None], float("-inf"))
    probs = sorted_logits.softmax(-1)
    cum = probs.cumsum(-1)
    drop = (cum - probs) > top_p[:, None]
    drop[:, 0] = False
    probs = probs.masked_fill(drop, 0.0)
    cum = probs.cumsum(-1)

    u = torch.empty(b, device = dev)
    for b, g in enumerate(generators):
        u[b] = torch.rand((), generator = g, device = g.device) if g is not None else torch.rand(())
    choice = torch.searchsorted(cum, (u * cum[:, -1])[:, None], right = True).clamp_max(v - 1)
    sampled = sorted_idx.gather(1, choice).squeeze(1)
    return torch.where(greedy, greedy_toks, sampled).tolist()

def make_generator(seed: Optional[int], device = "cpu") -> Optional[torch.Generator]:
    if seed is None:
        return None
    g = torch.Generator(device = device)
    g.manual_seed(seed)
    return g



