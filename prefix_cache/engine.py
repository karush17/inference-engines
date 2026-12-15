
import time
import torch
import unicodedata

from collections import defaultdict
from model import DecoderOnlyTransformer
from common import SYSTEM_PROMPTS, Request, KVCache, Config

class Engine:
    def __init__(self, cfg: Config):
        self.vocab_size = 256
        self.system_prompt_id = 0
        self.cfg = cfg
        self.system_hashes = defaultdict(KVCache)
        self.history_hashes = defaultdict(KVCache)
        self.queries = cfg.queries
        self.max_new_tokens = cfg.max_new_tokens
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = DecoderOnlyTransformer(cfg.model_dim, cfg.num_heads, cfg.head_dim, \
                                            cfg.num_layers, cfg.seq_len, cfg.dropout, \
                                                self.vocab_size)
        self.model.eval()
        self.system_tokens = self.map_text_to_tokens(self.clean_input(SYSTEM_PROMPTS[self.system_prompt_id]))
        self.history_tokens = list(self.system_tokens)

    def process_query(self):
        text = self.clean_input(self.get_input())
        while not text:
            text = self.clean_input(self.get_input())

        turn = self.map_text_to_tokens(f"User: {text} \n Assistant: ")
        max_prompt_len = self.cfg.seq_len - self.max_new_tokens
        if len(self.system_tokens) + len(turn) >= max_prompt_len:
            self.return_text("[message too long for context window]")
            return
        if len(self.history_tokens) + len(turn) >= max_prompt_len:
            self.history_tokens = list(self.system_tokens)

        tokens = self.history_tokens + turn
        entry, k, v = self.check_cache(tokens)
        request = Request(text, tokens, self.system_prompt_id, len(tokens), \
                          self.max_new_tokens, k, v)

        new_tokens, k, v = self.generate_tokens(request)
        self.history_tokens = tokens + new_tokens
        self.update_cache(self.history_tokens, k, v)
        self.return_text(self.clean_input(self.map_tokens_to_text(new_tokens)))

    def get_input(self):
        try:
            return input("You: ")
        except EOFError:
            raise SystemExit
        
    def clean_input(self, text):
        text = "".join(c for c in text if c.isspace() or unicodedata.category(c) not in ("Cc", "Cs"))
        return " ".join(text.split())

    @torch.no_grad()
    def generate_tokens(self, request: Request):
        if request.keys is None:
            cache_len, kv = 0, None
        else:
            cache_len, kv = request.keys.size(2), (request.keys, request.values)

        x = torch.tensor([request.tokens[cache_len:]], device = self.device)
        new_tokens = []
        for _ in range(self.max_new_tokens):
            logits, kv = self.model.forward(x, prefill_kvs = kv)
            next_token = logits[0, -1, :self.vocab_size].argmax().item()
            new_tokens.append(next_token)
            x = torch.tensor([[next_token]], device = self.device)
        return new_tokens, *kv

    def check_cache(self, tokens):
        for cache in (self.system_hashes, self.history_hashes):
            for n in sorted([entry.seq_len for entry in cache.values()], reverse = True):
                entry = cache.get(tuple(tokens[:n]))
                if entry is not None:
                    entry.ref_count += 1
                    entry.time_created = time.time_ns()
                    return entry, *entry.get_kvs_up_till(min(entry.seq_len, len(tokens) - 1))
        return None, None, None


    def update_cache(self, tokens, k, v):
        now = time.time_ns()
        n = len(self.system_tokens)
        system_key = tuple(tokens[:n])
        if system_key not in self.system_hashes:
            self.system_hashes[system_key] = KVCache.from_kvs(k.clone(), v.clone(), now)
        self.system_hashes[system_key].time_created = now

        n = k.size(2)
        self.history_hashes[tuple(tokens[:n])] = KVCache.from_kvs(k, v, now)
        self.evict_from_cache()

    def evict_from_cache(self):
        for cache in (self.system_hashes, self.history_hashes):
            excess = max(0, len(cache) - self.cfg.cache_threshold)
            idle = [key for key, value in cache.items() if value.ref_count <= 0]
            idle = sorted(idle, key = lambda x: cache[x].time_created)
            for key in idle[:excess]:
                del cache[key]


    def map_text_to_tokens(self, text):
        return list(text.encode("utf-8"))

    def map_tokens_to_text(self, tokens):
        return bytes(tokens).decode("utf-8", errors = "replace")

    def return_text(self, text):
        print(f"Assistant: {text}")








