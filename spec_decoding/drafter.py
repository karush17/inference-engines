import torch

@torch.no_grad()
def generate_draft_tokens(model, input_ids, attention_mask, lengths, k):
    draft_probs = []
    draft_tokens = []
    for idx in range(k):
        max_idx = int((lengths + idx).max())
        output = model(input_ids = input_ids[:, :max_idx], attention_mask = attention_mask)
        logits = output.logits
        probs = logits[:, lengths + idx - 1].softmax(-1)
        tokens = torch.multinomial(probs, 1).squeeze(1)
        draft_probs.append(probs)
        draft_tokens.append(tokens)
    return torch.stack(draft_probs, dim = 1), torch.stack(draft_tokens, dim = 1)


