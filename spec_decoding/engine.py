import torch

from copy import deepcopy
from queue import Queue, Empty
from utils import Config
from models import load_models_and_tokenizer

MAX_LEN = 5

class Engine():
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.tokenizer, self.draft_model, self.verifier_model = load_models_and_tokenizer(cfg)
        self.spec_steps = cfg.spec_steps
        self.temperature = cfg.temperature
        self.max_new_tokens = cfg.max_new_tokens
        self.batch_size = cfg.batch_size
        self.pad_token_id = self.tokenizer.pad_token_id
        self.eos_token_id = self.tokenizer.eos_token_id
        self.compute_bound_batch_size = cfg.compute_bound_batch_size
        self.acceptance_threshold = cfg.acceptance_threshold
        self.last_five_rates = []
        self.producer = Queue()
        self.consumer = Queue()

    def add_query(self, query):
        self.producer.put(query)
        if self.producer.qsize() >= self.batch_size:
            self.process()

    def clear(self):
        self.producer = Queue()

    @torch.no_grad()
    def generate_draft_tokens(self, input_ids, rows, lengths, k):
        draft_probs = []
        draft_tokens = []
        for idx in range(k):
            pos = lengths + idx
            output = self.draft_model(input_ids = input_ids[:, :int(pos.max())])
            logits = output.logits
            probs = (logits[rows, lengths + idx - 1] / self.temperature).softmax(-1)
            token = torch.multinomial(probs, 1).squeeze(1).to(input_ids.dtype)
            input_ids[rows, pos] = token
            draft_probs.append(probs)
            draft_tokens.append(token)
        return input_ids, torch.stack(draft_probs, dim = 1), torch.stack(draft_tokens, dim = 1)

    @torch.no_grad()
    def verify_draft_tokens(self, draft_tokens, draft_probs, teacher_probs):
        b, k, V = draft_probs.shape
        idx = draft_tokens[..., None]

        q = draft_probs.gather(-1, idx).squeeze(-1)
        p = teacher_probs[:, :k].gather(-1, idx).squeeze(-1)

        accepted = torch.rand_like(q) * q < p
        n_acc = accepted.long().cumprod(dim=1).sum(dim=1)

        q_pad = torch.cat([draft_probs, draft_probs.new_zeros(b, 1, V)], dim=1)
        pos = n_acc[:, None, None].expand(-1, 1, V)
        p_next = teacher_probs.gather(1, pos).squeeze(1)
        q_next = q_pad.gather(1, pos).squeeze(1)

        residual = (p_next - q_next).clamp_min(0)
        residual = torch.where(residual.sum(-1, keepdim=True) > 0, residual, p_next)
        next_tok = torch.multinomial(residual, 1)

        out = torch.cat([draft_tokens, draft_tokens.new_zeros(b, 1)], dim=1)
        out.scatter_(1, n_acc[:, None], next_tok)

        num_valid = n_acc + 1
        mask = torch.arange(k + 1, device=out.device) < num_valid[:, None]
        return out.masked_fill(~mask, self.pad_token_id), num_valid

    def tokenize(self, prompts):
        batch = self.tokenizer(prompts, padding = True, truncation = True, return_tensors = "pt")
        input_ids = batch["input_ids"]
        return input_ids, torch.Tensor([input_ids.shape[-1]] * input_ids.shape[0]).to(torch.long)

    def decode(self, sequences):
        texts = self.tokenizer.batch_decode(sequences, skip_special_tokens = True)
        return texts

    @torch.no_grad()
    def get_verifier_probs(self, input_ids, rows, lengths, k):
        output = self.verifier_model(input_ids = input_ids[:, :int(lengths.max()) + k])
        logits = output.logits
        steps = torch.arange(k + 1)
        pos = lengths[:, None] - 1 + steps
        return (logits[rows[:, None], pos] / self.temperature).softmax(-1), steps

    @torch.no_grad()
    def generate_spec_off(self, prompts, prompt_lens):
        b, p = prompts.shape
        limit = prompt_lens + self.max_new_tokens
        rows = torch.arange(b)
        lengths = prompt_lens.clone()
        seqs = torch.zeros(b, max(p, int(limit.max())), dtype = torch.long)
        seqs[:, :p] = prompts
        done = torch.zeros(b, dtype = torch.bool)

        while not done.all():
            active = ~done
            end = int(lengths[active].max())
            output = self.verifier_model(input_ids = seqs[:, :end])
            logits = output.logits

            r = rows[active]
            probs = (logits[r, lengths[r] - 1] / self.temperature).softmax(-1)
            token = torch.multinomial(probs, 1).squeeze(1).to(seqs.dtype)
            seqs[r, lengths[r]] = token
            lengths[r] += 1
            done[r] = (token == self.eos_token_id) | (lengths[r] >= limit[r])

        offsets = torch.arange(self.max_new_tokens)
        out = seqs.gather(1, prompt_lens[:, None] + offsets)
        out = out.masked_fill(offsets >= lengths[:, None] - p, self.eos_token_id)
        return out, lengths - p, None

    def generate(self, prompts, prompt_lens):
        b, p = prompts.shape
        if b > self.compute_bound_batch_size or sum(self.last_five_rates) / MAX_LEN > self.acceptance_threshold:
            return self.generate_spec_off(prompts, prompt_lens)
        limit = prompt_lens + self.max_new_tokens
        rows = torch.arange(b)
        rates = torch.zeros_like(rows)
        counts = 0
        lengths = prompt_lens.clone()
        seqs = torch.zeros(b, max(p, int(limit.max()) + self.spec_steps + 1), dtype = torch.long)
        seqs[:, :p] = prompts
        done = torch.zeros(b, dtype = torch.bool)

        while not done.all():
            active = ~done
            seqs, draft_probs, draft_tokens = self.generate_draft_tokens(seqs, rows, lengths, self.spec_steps)
            verifier_probs, steps = self.get_verifier_probs(seqs, rows, lengths, self.spec_steps)
            out, valid = self.verify_draft_tokens(draft_tokens, draft_probs, verifier_probs)
            seqs[rows[:, None], lengths[:, None] + steps] = out
            is_eos = (out == self.eos_token_id) & (steps < valid[:, None])
            has_eos = is_eos.any(dim = 1)
            first_eos = is_eos.int().argmax(dim = 1)
            advance = torch.where(has_eos, first_eos + 1, valid)
            advance = advance.masked_fill(done, 0)
            lengths = torch.minimum(lengths + advance, limit)
            done = done | has_eos | (lengths >= limit)
            rates = rates + (valid - 1) * active
            counts += 1

        return seqs[:, p:], lengths - p, rates / (counts * self.spec_steps)

    def process(self):
        batch = [self.producer.get() for _ in range(min(self.batch_size, self.producer.qsize()))]
        if not batch:
            return self.consumer
        prompts = [req.input_text for req in batch]
        input_ids, lengths = self.tokenize(prompts)
        sequences, lengths, rates = self.generate(input_ids, lengths)
        texts = self.decode(sequences)
        if rates is None:
            for req, text in zip(batch, texts):
                req.output_text = text
                req.reason = "compute bound batch"
        else:
            for req, text, rate in zip(batch, texts, rates):
                raw_rate = rate.item()
                req.output_text = text
                req.spec = True
                req.rate = raw_rate
                self.last_five_rates.append(raw_rate)
        for req in deepcopy(batch):
            self.consumer.put(req)
        while len(self.last_five_rates) > MAX_LEN:
            self.last_five_rates.pop(0)

    def get_results(self):
        batch = []
        while True:
            try:
                batch.append(self.consumer.get_nowait())
            except Empty:
                return batch

