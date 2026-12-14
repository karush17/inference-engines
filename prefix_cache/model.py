import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEmbedding(nn.Module):
    def __init__(self, model_dim, max_seq_len = 2048, base = 10000.0):
        super().__init__()
        self.model_dim = model_dim
        self.max_seq_len = max_seq_len
        self.base = base
        pe = torch.zeros(self.max_seq_len, self.model_dim)
        pos = torch.arange(self.max_seq_len).unsqueeze(1).float()
        i = torch.arange(0, self.model_dim, 2).float()
        div_term = base ** (i / self.model_dim)
        angle = pos / div_term

        pe[:, ::2] = torch.sin(angle)
        pe[:, 1::2] = torch.cos(angle)
        self.register_buffer("pe", pe.unsqueeze(0), persistent = False)

    def forward(self, x, start_pos = 0):
        return x + self.pe[:, start_pos : start_pos + x.size(1)]


class Attention(nn.Module):
    def __init__(self, model_dim, num_heads, head_dim):
        super().__init__()
        assert model_dim == num_heads * head_dim, "model dim != heads * head_dim."
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.q = nn.Linear(self.model_dim, self.model_dim)
        self.k = nn.Linear(self.model_dim, self.model_dim)
        self.v = nn.Linear(self.model_dim, self.model_dim)
        self.o = nn.Linear(self.model_dim, self.model_dim)

    def forward(self, x, prefill_kvs = None, causal = True):
        b, s_q, _ = x.shape
        q, k, v = (project(x).reshape(b, s_q, self.num_heads,
                    self.head_dim) for project in (self.q, self.k, self.v))

        if prefill_kvs is not None:
            k_past, v_past = prefill_kvs
            k = torch.cat([k_past, k], dim = 1)
            v = torch.cat([v_past, v], dim = 1)
        new_cache = (k, v)
        s_k = k.size(1)

        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        qk = torch.einsum("bhqd,bhkd->bhqk", q, k)

        if causal:
            mask = torch.ones((s_q, s_k), dtype = torch.bool, device = x.device) \
                        .tril(diagonal = s_k - s_q)
            qk = torch.where(mask, qk, -torch.inf)
        attn = torch.softmax(qk / math.sqrt(self.head_dim), dim = -1)
        attn_out = torch.einsum("bhqk,bhkd->bhqd", attn, v)

        out = attn_out.transpose(2, 1).reshape(b, s_q, self.model_dim)
        return self.o(out), new_cache


class TransformerBlock(nn.Module):
    def __init__(self, model_dim, num_heads, head_dim):
        super().__init__()
        assert model_dim == num_heads * head_dim, "model dim != heads * head_dim."
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.pre_layer_norm = nn.LayerNorm(self.model_dim)
        self.attention = Attention(self.model_dim, self.num_heads, self.head_dim)
        self.layer_norm = nn.LayerNorm(self.model_dim)
        self.mlp_1 = nn.Linear(self.model_dim, 4 * self.model_dim)
        self.mlp_2 = nn.Linear(4 * self.model_dim, self.model_dim)

    def forward(self, x, prefill_kvs = None):
        z = self.pre_layer_norm(x)
        attn, new_cache = self.attention(z, prefill_kvs = prefill_kvs)
        attn = attn + x
        z = self.layer_norm(attn)
        z = self.mlp_2(F.relu(self.mlp_1(z)))
        return z + attn, new_cache


class DecoderOnlyTransformer(nn.Module):
    def __init__(self, model_dim, num_heads, head_dim, num_layers, max_seq_len, dropout, vocab_size):
        super().__init__()
        assert model_dim == num_heads * head_dim, "model dim != heads * head_dim."
        self.vocab_size = vocab_size
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.embedding = nn.Embedding(self.vocab_size, self.model_dim)
        self.pos_embedding = PositionalEmbedding(self.model_dim, max_seq_len = self.max_seq_len)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(self.model_dim)
        self.blocks = nn.ModuleList([TransformerBlock(self.model_dim, self.num_heads, self.head_dim) for _
                       in range(self.num_layers)])
        self.lm_head = nn.Linear(self.model_dim, self.vocab_size)

    def forward(self, x, prefill_kvs = None):
        start_pos = 0 if prefill_kvs is None else prefill_kvs[0].size(2)
        assert start_pos + x.size(1) <= self.max_seq_len, "cache + prompt len > max_seq_len."
        z = self.embedding(x) * (math.sqrt(self.model_dim))
        z = self.dropout(self.pos_embedding(z, start_pos = start_pos))
        ks, vs = [], []
        for i, f in enumerate(self.blocks):
            layer_cache = None if prefill_kvs is None else (prefill_kvs[0][i], prefill_kvs[1][i])
            z, (k, v) = f(z, prefill_kvs = layer_cache)
            ks.append(k); vs.append(v)
        z = self.layer_norm(z)
        return self.lm_head(z), (torch.stack(ks, dim = 0), torch.stack(vs, dim = 0))
