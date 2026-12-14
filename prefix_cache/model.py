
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

    def forward(self, x):
        return x * self.pe[:, :x.size(1)]

class Attention(nn.Module):
    def __init__(self, model_dim, num_heads, head_dim):
        assert model_dim == num_heads * head_dim, "model dim != heads * head_dim."
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.q = nn.Linear(self.model_dim, self.model_dim)
        self.k = nn.Linear(self.model_dim, self.model_dim)
        self.v = nn.Linear(self.model_dim, self.model_dim)
        self.o = nn.Linear(self.model_dim, self.model_dim)

    def forward(self, x, prefill_kvs = None, causal = True):
        b, s, _ = x.shape
        if prefill_kvs:
            q = self.q(x).reshape(b, s, self.num_heads, self.head_dim).transpose(2, 1)
            k, v = prefill_kvs
        else:
            q, k, v = (project(x).reshape(b, s, self.num_heads, \
                        self.head_dim).transpose(2, 1) for project in (self.q, self.k, self.v))

        qk = torch.einsum("bhsd,bhsa->bhda", q, k)
        if causal:
            mask = torch.tril(torch.ones((s, s)))
            qk = torch.where(mask, qk, -torch.inf)
        attn = torch.softmax(qk / torch.sqrt(self.head_dim), dim = -1)
        attn_out = torch.einsum("bhsa,bhad->bhsd", attn, v)

        out = attn_out.transpose(2, 1).reshape(b, s, self.model_dim)
        return self.out(out)


class TransformerBlock(nn.Module):
    def __init__(self, model_dim, num_heads, head_dim):
        assert model_dim == num_heads * head_dim, "model dim != heads * head_dim."
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.pre_layer_norm = nn.LayerNorm(self.model_dim)
        self.attention = Attention(self.model_dim, self.num_heads, self.head_dim)
        self.layer_norm = nn.LayerNorm(self.model_dim)
        self.mlp = nn.Linear(self.model_dim, self.model_dim)

    def forward(self, x, prefill_kvs = None):
        z = self.pre_layer_norm(x)
        attn = self.attention.forward(z, prefill_kvs = prefill_kvs) + x
        z = self.layer_norm(z)
        z = self.mlp(z) + attn
        return z

class DecoderOnlyTransformer(nn.Module):
    def __init__(self, model_dim, num_heads, head_dim, num_layers, max_seq_len, dropout, vocab_size):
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
        self.blocks = [TransformerBlock(self.model_dim, self.num_heads, self.head_dim) for _ \
                       in range(self.num_layers)]
        self.lm_head = nn.Linear(self.model_dim, self.vocab_size)

    def forward(self, x, prefill_kvs = None):
        z = self.embedding(x) * (torch.sqrt(self.model_dim))
        z = self.dropout(self.pos_embedding(z))
        for i, f in enumerate(self.blocks): z = f.forward(z, prefill_kvs = (prefill_kvs[0][i], prefill_kvs[1][i]))
        z = self.layer_norm(z)
        return self.lm_head(z)





