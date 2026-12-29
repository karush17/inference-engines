import torch

from utils import Config
from models import load_models_and_tokenizer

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
        self.batch = []
        self.decoded_outs = []

    def add_query(self, id, query):
        self.batch.append((id, query))

    def get_results(self):
        return self.decoded_outs

    @torch.no_grad()
    def generate_draft_tokens(self, input_ids, rows, lengths, k):
        draft_probs = []
        draft_tokens = []
        for idx in range(k):
            pos = lengths + idx
            output = self.draft_model(input_ids = input_ids[:, :int(pos.max())])
            logits = output.logits
            probs = logits[:, lengths + idx - 1].softmax(-1)
            token = torch.multinomial(probs, 1).squeeze(1)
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
        print(n_acc)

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
        pass

    def decode(self, sequences):
        pass

    def get_verifier_probs(self, input_ids, rows, lengths, k):
        output = self.verifier_model(input_ids = input_ids[:, int(lengths.max()) + k])
        logits = output.logits
        steps = torch.arange(k + 1)
        pos = lengths[:, None] - 1 + steps
        return logits[rows[:, None], pos].softmax(-1), steps

    def generate(self, prompts, prompt_lens):
        b, p = prompts.shape
        limit = prompt_lens + self.max_new_tokens
        rows = torch.arange(b)
        lengths = prompt_lens.clone()
        seqs = torch.zeros(b, max(p, int(limit.max()) + self.spec_steps + 1))
        seqs[:, :p] = prompts
        done = torch.zeros(b, dtype = torch.bool)

        while not done.all():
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

        return seqs, lengths





# a = torch.randint(0, 256, size = (4, 10))
# x = torch.rand(4, 10, 256)
# y = torch.rand(4, 11, 256)
# out, valids = verify_draft_tokens(a, x, y)
# print(out.shape, valids.shape)






