from __future__ import annotations
from collections import deque
from typing import List, Optional

import torch
from model import masked_attention

class ContiguousKVCache:
    def __init__(self, num_layers, batch, max_len, n_kv_heads, head_dim, dtype, device, scale):
        shape = (num_layers, batch, max_len, n_kv_heads, head_dim)
        self.k = torch.zeros(shape, dtype = dtype, device = device)
        self.v = torch.zeros(shape, dtype = dtype, device = device)
        self.lengths = torch.zeros(batch, dtype = torch.long, device = device)
        self.max_len, self.scale, self.mode = max_len, scale, "prefill"

    def attend(self, layer, q, k, v):
        return self._prefill(layer, q, k, v) if self.mode == "prefill" else self._decode(layer, q, k, v)

    def _prefill(self, layer, q, k, v):
        s = q.shape[1]
        assert s <= self.max_len
        self.k[layer, :, :, :s] = k
        self.v[layer, :, :, :s] = v
        i = torch.arange(s, device = self.device)
        mask = (i[None, :] <= i[:, None])[None, None, :, :]
        self.lengths += s
        return masked_attention(q, k, v, mask, self.scale)

    def _decode(self, layer, q, k, v):
        assert q.shape[1] == 1
        b = q.shape[0]
        rows = torch.arange(b, device = q.device)
        pos = self.lengths
        assert int(pos.max()) < self.max_len, "contiguous cache full."
        self.k[layer, rows, pos] = k[:, 0]
        self.v[layer, rows, pos] = v[:, 0]
        t = int(pos.max()) + 1
        j = torch.arange(t, device = q.device)
        mask = (j[None, :] <= pos[:, None])[:, None, None, :]
        self.lengths += 1
        return masked_attention(q, self.k[layer, :, :t], self.v[layer, :, :t], mask, self.scale)






    