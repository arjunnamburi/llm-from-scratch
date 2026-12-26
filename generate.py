import torch
import torch.nn.functional as F


def sample_next(logits, temp=1.0, top_k=None, top_p=None):
    """logits: (B, V) at the last position -> next token ids (B, 1)."""
    if temp == 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temp
    if top_k is not None:
        kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
        logits = torch.where(logits >= kth, logits, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    if top_p is not None:
        sorted_p, sorted_idx = torch.sort(probs, descending=True)
        cs = torch.cumsum(sorted_p, dim=-1)
        sorted_p[(cs - sorted_p) >= top_p] = 0
        sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True)
        rank = torch.multinomial(sorted_p, num_samples=1)
        return torch.gather(sorted_idx, -1, rank)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def generate(model, idx, max_new_tokens, temp=1.0, top_k=None, top_p=None, stop_ids=()):
    """idx: (1, T) prompt ids. Returns prompt + generated ids."""
    for _ in range(max_new_tokens):
        logits = model(idx)[:, -1, :]                       # full forward every step (no KV cache)
        nxt = sample_next(logits.float(), temp, top_k, top_p)
        idx = torch.cat([idx, nxt], dim=-1)
        if nxt.item() in stop_ids:                          # batch size 1
            break
    return idx
