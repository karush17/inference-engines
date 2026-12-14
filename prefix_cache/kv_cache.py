
from typing import Tuple

import torch
from dataclasses import dataclass

# KV cache format: (k, v), each [layers, batch, seq_len, num_heads, head_dim]

@dataclass
class KVCache:
    prefix: str
    seq_len: int
    batch_size: int
    keys: torch.Tensor
    values: torch.Tensor
    ref_count: int = 0
    time_created: int = 0

    def __post_init__(self):
        self.layers, _, _, self.num_heads, self.head_dim = self.keys.shape
        self.model_dim = self.num_heads * self.head_dim

    def get_kvs_up_till(self, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
        assert n <= self.seq_len, 'index bigger than sequence length.'
        return self.keys[:, :, :n, :, :], self.values[:, :, :n, :, :]

    @staticmethod
    def from_kvs(cls, keys: torch.Tensor, values: torch.Tensor, timestamp: int = 0) -> 'KVCache':
        _, batch_size, seq_len, _, _ = keys.shape
        return cls(None, seq_len, batch_size, keys, values, time_created = timestamp)




