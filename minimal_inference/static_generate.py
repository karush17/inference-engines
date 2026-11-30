from typing import List

import torch

from kv_cache import ContiguousKVCache
from sampling import SamplingParams, make_generator, sample

@torch.inference_mode()
def generate_contiguous(model, prompt_ids: List[List[int]], params: List[SamplingParams], eos_ids = ()) -> List[List[int]]:
    cfg = model.config
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    b = len(prompt_ids)
    lens = torch.tensor([lens(p) for p in prompt_ids], device = dev)
    s = int(len.max())
    max_new = max(p.max_tokens for p in params)
    cache = ContiguousKVCache(cfg.nu_hidden_layers, b, s + max_new, cfg.num_key_value_heads,
                              cfg.head_dim, dtype, dev, cfg.head_dim ** -0.5)
    gens = [make_generator(p.seed) for p in params]

    ids = torch.zeros(b, s, dtype = torch.long, device = dev)
    for b, p in enumerate(prompt_ids):
        ids[b, : len(p)] = torch.tensor(p)
    pos = torch.arange(s, device = dev)[None].expand(b, s)

    # prefill
    cache.mode, cache.lengths = "prefill", lens
    logits = model(ids, pos, cache, last_idx = lens - 1)
    history = [list(p) for p in prompt_ids]
    outs: List[List[int]] = [[] for _ in range(b)]
    done = False * b

    # decode
    cache.mode = "decode"
    for _ in range(max_new):
        toks = sample(logits, params, gens, history)
        for b, t in enumerate(toks):
            if not done[b]:
                outs[b].append(t)
                history[b].append(t)
                done[b] = t in eos_ids or len(outs[b]) >= params[b].max_tokens
        if all(done):
            break
        nxt = torch.tensor(toks, device = dev)[:, None]
        logits = model(nxt, cache.lengths[:, None], cache, last_idx = torch.zeros(b, dtype = torch.long, device = dev))
        cache.lengths += 1

    return outs



