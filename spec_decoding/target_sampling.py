
import torch

def verify_draft_tokens(draft_tokens, draft_probs, teacher_probs, pad_id=-100):
    """
    draft_tokens:  (b, k), sampled from draft_probs
    draft_probs:   (b, k, V)
    teacher_probs: (b, k+1, V)
    returns: tokens (b, k+1), num_valid (b,) in [1, k+1]
    """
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
    return out.masked_fill(~mask, pad_id), num_valid


a = torch.randint(0, 256, size = (4, 10))
x = torch.rand(4, 10, 256)
y = torch.rand(4, 11, 256)
out, valids = verify_draft_tokens(a, x, y)
print(out.shape, valids.shape)

