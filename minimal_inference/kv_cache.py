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
        return masked_attention(q, self.k[layer, :, :t], self.v[layer, :, :t], mask, self.scale)


class BlockAllocator:
    def __init__(self, num_blocks: int):
        self.num_blocks = num_blocks
        self._free = deque(range(num_blocks))
        self._used: set[int] = set()

    @property
    def num_free(self) -> int:
        return len(self._free)

    def can_allocate(self, n: int) -> bool:
        return n <= len(self._free)

    def allocate(self, n: int) -> List[int]:
        if n > len(self._free):
            raise MemoryError(f"need {n} kv blocks, only {len(self._free)} are free")
        out = [self._free.popleft() for _ in range(n)]
        self._used.update(out)
        return out

    def free(self, blocks: List[int]) -> None:
        for b in blocks:
            if b not in self._used:
                raise RuntimeError(f"double free / foreign block {b}")
            self._used.remove(b)
            self._free.append(b)


class PagedKVCache:
    def __init__(self, num_layers, num_blocks, block_size, n_kv_heads, head_dim, dtype, device):
        self.block_size, self.num_blocks = block_size, num_blocks
        shape = (num_blocks * block_size, n_kv_heads, head_dim)
        self.k = [torch.zeros(shape, dtype = dtype, device = device) for _ in range(num_layers)]
        self.v = [torch.zeros(shape, dtype = dtype, device = device) for _ in range(num_layers)]
        self.allocator = BlockAllocator(num_blocks)

    @staticmethod
    def num_blocks_for_memory(budget_bytes, num_layers, block_size, n_kv_heads, head_dim, dtype):
        per_block = 2 * num_layers * block_size * n_kv_heads * head_dim * torch.finfo(dtype).bits // 8
        return max(1, budget_bytes // per_block)


class PagedAttentionBackend:
    def __init__(self, cache: PagedKVCache, block_tables: List[List[int]],
                 q_lens: List[int], ctx_lens: List[int], scale: float, device):
        bs = cache.block_size
        self.cache, self.scale = cache, scale
        b = len(q_lens)
        max_q, max_ctx = max(q_lens), max(ctx_lens)
        max_blocks = max(len(t) for t in block_tables)
        bt = torch.zeros(b, max_blocks, dtype = torch.long)
        for b, t in enumerate(block_tables):
            bt[b, :len(t)] = torch.tensor(t, dtype = torch.long)
        q_lens_t = torch.tensor(q_lens)
        ctx_t = torch.tensor(ctx_lens)

        # slot mapping for the new tokens
        i = torch.arange(max_q)
        self.q_valid = i[None, :] < q_lens_t[:, None] # [b, max_q]
        pos = (ctx_t - q_lens_t)[:, None] + i[None, :] # absolute positions
        pos = torch.where(self.q_valid, pos, 0)
        slots = bt.gather(1, pos // bs) * bs + pos % bs
        self.write_slots = slots[self.q_valid].to(device) # [num_new_tokens]

        # gather indices for every context token
        j = torch.arange(max_ctx)
        kv_valid = j[None, :] < ctx_t[:, None] # [b, max_ctx
        jj = torch.where(kv_valid, j[None, :], 0)
        self.read_slots = (bt.gather(1, jj // bs) * bs + jj % bs).to(device)

        # causal mask: query i (pos: ctx*q+i) sees key_j iff j <= that pos and j < ctx
        qpos = (ctx_t - q_lens_t)[:, None] + i[None, :]
        mask = (j[None, None, :] <= qpos[:, :, None]) & kv_valid[:, None, :]
        self.mask = mask[:, None].to(device)
        self.q_valid = self.q_valid.to(device)

    def attend(self, layer, q, k, v):
        kc, vc = self.cache.k[layer], self.cache.v[layer]
        kc[self.write_slots] = k[self.q_valid]
        vc[self.write_slots] = v[self.q_valid]
        k = kc[self.read_slots]
        v = vc[self.read_slots]
        return masked_attention(q, k, v, self.mask, self.scale)


    