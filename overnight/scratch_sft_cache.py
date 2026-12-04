"""Greedy decoding with one logical cache clock for variable-length prompts."""
import torch

from scratch_sft import EOS


@torch.inference_mode()
def cached_decode(model, group, cap):
    from scratch_cache import decode, prefill

    batch = len(group)
    lengths = [len(ex['pre']) for ex in group]
    shortest, longest = min(lengths), max(lengths)
    common = shortest
    device = next(model.parameters()).device
    capacity = longest + cap
    prompt = torch.full((batch, capacity), EOS, device=device, dtype=torch.long)
    for i, ex in enumerate(group):
        prompt[i, :lengths[i]] = torch.tensor(ex['pre'], device=device)
    lengths = torch.tensor(lengths, device=device)
    done = torch.zeros(batch, device=device, dtype=torch.bool)
    output = torch.full((batch, cap), EOS, device=device, dtype=torch.long)
    idx = torch.arange(batch, device=device)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        scores, cache = prefill(model, prompt[:, :common], capacity)
        for t in range(common, capacity):
            slot = t - lengths
            writing = (slot >= 0) & (slot < cap) & ~done
            candidate = scores.argmax(dim=-1)
            token = torch.where(t < lengths, prompt[:, t], torch.where(writing, candidate, EOS))
            index = slot.clamp(0, cap-1)
            output[idx, index] = torch.where(writing, token, output[idx, index])
            done |= (writing & (token == EOS)) | (slot >= cap-1)
            if bool(done.all()):
                break
            scores = decode(model, token[:, None], cache)
    return output
