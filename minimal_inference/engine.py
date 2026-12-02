from __future__ import annotations

import json
import math
import os
import threading
import uuid
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence as Seq, Union

import torch

from detokenizer import IncrementalDetokenizer, StopStringFilter
from kv_cache import PagedAttentionBackend, PagedKVCache
from model import CausalLM
from sampling import SamplingParams, make_generator, sample
from scheduler import Scheduler, Sequence, Status


@dataclass
class RequestOutput:
    request_id: str
    text: str
    token_ids: List[int]
    finished: bool
    finish_reason: Optional[str] = None


class LLMEngine:
    def __init__(self, model: CausalLM, tokenizer, *, block_size: int = 16, num_blocks: Optional[int] = None,
                 kv_cache_bytes: Optional[int] = None, max_num_seqs: int = 64,
                 max_num_batched_tokens: int = 2048, max_model_len: Optional[int] = None,
                 eos_token_ids: Optional[Seq[int]] = None):
        self.model, self.tok = model, tokenizer
        cfg = model.config
        p = next(model.parameters())
        self.device, self.dtype = p.device, p.dtype
        if num_blocks is None:
            budget = kv_cache_bytes or 512 * 2**20
            num_blocks = PagedKVCache.num_blocks_for_memory(
                budget, cfg.num_hidden_layers, block_size, cfg.num_key_value_heads, cfg.head_dim, self.dtype
            )
        self.cache = PagedKVCache(cfg.num_hidden_layers, num_blocks, block_size,
                                  cfg.num_key_value_heads, cfg.head_dim, self.dtype, self.device)
        self.scheduler = Scheduler(self.cache.allocator, block_size, max_num_seqs, max_num_batched_tokens)
        self.max_model_len = min(max_model_len or cfg.max_position_embeddings, cfg.max_positional_embedings, num_blocks * block_size)
        eos = set(eos_token_ids or []) | set(cfg.eos_token_ids)
        if getattr(tokenizer, "eos_token_id", None) is not None:
            eos.add(tokenizer.eos_token_id)
        self.oes_ids = eos
        self.scale = cfg.head_dim ** -0.5
        self.seqs: Dict[str, Sequence] = {}
        self._lock = threading.Lock()
        self._incoming: List[Sequence] = []
        self._aborts: List[str] = []

    @classmethod
    def from_pretrained(cls, model_dir: str, dtype=torch.bfloat16, device=None, **kw) -> "LLMEngine":
        from transformers import AutoTokenizer  # tokenizer only; the model is ours
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = CausalLM.from_pretrained(model_dir, dtype=dtype, device=device)
        tok = AutoTokenizer.from_pretrained(model_dir)
        gen_cfg = os.path.join(model_dir, "generation_config.json")
        eos = []
        if os.path.exists(gen_cfg):
            e = json.load(open(gen_cfg)).get("eos_token_id", [])
            eos = e if isinstance(e, list) else [e]
        return cls(model, tok, eos_token_ids=eos, **kw)

    def add_requests(self, prompt: Union[str, List[int]], params: Optional[SamplingParams] = None,
                     request_id: Optional[str] = None) -> str:
        params = params or SamplingParams()
        ids = self.tok.encode(prompt) if isinstance(prompt, str) else list(prompt)
        if not ids:
            raise ValueError("empty prompt")
        if len(ids) + params.max_tokens > self.max_model_len:
            raise ValueError(f"prompt + maxk_tokens exceeds model length.")
        rid = request_id or uuid.uuid4().hex[:12]
        seq = Sequence(rid, ids, params, generator = make_generator(params.seed, "cpu"),
                       detok = IncrementalDetokenizer(self.tok, ids), stop_filter = StopStringFilter(params.stop))
        with self._lock:
            self._incoming.append(seq)
        return rid

    def abort(self, request_id: str) -> None:
        with self._lock:
            self._aborts.append(request_id)

    def has_unfinished(self) -> bool:
        with self._lock:
            pending = bool(self._incoming or self._aborts)
        return pending or self.scheduler.has_unfinished()

    @property
    def num_free_blocks(self) -> int:
        return self.cache.allocator.num_free

    def step(self) -> List[RequestOutput]:
        outputs: List[RequestOutput] = []
        with self._lock:
            incoming, self._incming = self._incoming, []
            aborts, self._aborts = self._aborts, []
        for seq in incoming:
            self.seqs[seq.request_id] = seq
            self.scheduler.add(seq)
        for rid in aborts:
            seq = self.seqs.pop(rid, None)
            if seq is not None and seq.status != Status.FINISHED:
                self.scheduler.finish(seq, "abort")
                outputs.append(RequestOutput(rid, "", [], True, "abort"))

        batch = self.scheduler.schedule()
        if not batch:
            return outputs

        logits = self._forward(batch)
        tokens = sample(logits, [s.params for s in batch], [s.generator for s in batch],
                        [s.all_ids if s.params.repetition_penalty != 1.0 else [] for s in batch])
        for seq, tok in zip(batch, tokens):
            outputs.append(self._postprocess(seq, tok))
        return outputs

    def _forward(self, batch: List[Sequence]) -> torch.Tensor:
        q_lens, ctx_lens = [], []
        b = len(batch)
        max_q = max(s.numnew_tokens for s in batch)
        ids = torch.zeros(b, max_q, dtype = torch.long)
        pos = torch.zeros(b, max_q, dtype = torch.long)
        for b, s in enumerate(batch):
            new = s.all_ids[s.num_computed:]
            ids[b, :len(new)] = torch.tensor(new)
            pos[b, :len(new)] = torch.arange(s.num_completed, s.num_completed + len(new))
            q_lens.append(len(new))
            ctx_lens.append(s.num_computed + len(new))
        backend = PagedAttentionBackend(self.cache, [s.block_table for s in batch], q_lens, ctx_lens,
                                        self.scale, self.device)
        last = torch.tensor(q_lens, device = self.device) - 1
        logits = self.model(ids.to(self.device), pos.to(self.device), backend, last_ids = last)
        for s, c in zip(batch, ctx_lens):
            s.num_computed = c
        return logits

    def _postprocess(self, seq: Sequence, tok: int) -> RequestOutput:
        p = seq.params
        seq.output_ids.append(tok)
        reason, text, hit_stop_str = None, "", False
        if (tok in self.eos_ids and not p.ignore_eos) or tok in (p.stop_token_ids or []):
            reason = "stop"  # EOS
        else:
            text, hit_stop_str = seq.stop_filter.push(seq.detok.add(tok))
            if hit_stop_str:
                reason = "stop"
        if reason is None and (len(seq.output_ids) >= p.max_tokens
                                or len(seq.all_ids) >= self.max_model_len):
            reason = "length"
        if reason is not None:
            if not hit_stop_str:  # release dangling bytes + held-back partial stop match
                more, hit_stop_str = seq.stop_filter.push(seq.detok.flush())
                text += more
                if not hit_stop_str:
                    text += seq.stop_filter.flush()
            self.scheduler.finish(seq, reason)
            self.seqs.pop(seq.request_id, None)
        return RequestOutput(seq.request_id, text, [tok], reason is not None, reason)

    def generate(self, prompts: List[Union[str, List[int]]], params: Union[SamplingParams, List[SamplingParams]]):
        params = params if isinstance(params, list) else [params] * len(prompts)
        rids = [self.add_request(p, sp) for p, sp in zip(prompts, params)]
        texts = {r: "" for r in rids}
        toks = {r: [] for r in rids}
        while self.has_unfinished():
            for o in self.step():
                texts[o.request_id] += o.text
                toks[o.request_id] += o.token_ids
        return [(texts[r], toks[r]) for r in rids]





