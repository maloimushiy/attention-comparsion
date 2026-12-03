"""Dense window oracle and continuity of the trained model's recurrent cache."""
import torch
import torch.nn.functional as F

from recall_model import RecallModel, window_attention


def check_window():
    torch.manual_seed(29)
    for length in (1, 63, 64, 65, 137):
        q, k, v = torch.randn(3, 2, 2, length, 8).unbind()
        q.requires_grad_()
        pos = torch.arange(length)
        age = pos[:, None] - pos
        dense = F.scaled_dot_product_attention(q, k, v, attn_mask=(age >= 0) & (age < 64))
        y = window_attention(q, k, v)
        torch.testing.assert_close(y, dense)
        probe = torch.randn_like(y)
        torch.testing.assert_close(torch.autograd.grad((y*probe).sum(), q)[0],
                                   torch.autograd.grad((dense*probe).sum(), q)[0])


@torch.inference_mode()
def check_cache():
    torch.manual_seed(29)
    for mode in ("hybrid", "window"):
        model = RecallModel(mode, 256, 8, 4).eval().cuda()
        model.load_state_dict(torch.load(f"runs/scale-v1/{mode}-large-s73/final.pt", weights_only=True))
        x = torch.randint(0, 1024, (2, 128), device="cuda")
        pos = torch.tensor([[0, 31, 63, 64], [0, 31, 63, 64]], device="cuda")
        prefix = model(x, pos)[0]
        x[:, 65:] = (x[:, 65:] + 1) % 1024
        torch.testing.assert_close(prefix, model(x, pos)[0])
    for mode in ("linear", "decay", "sharp"):
        model = RecallModel(mode, 256, 8, 4).eval().cuda()
        model.load_state_dict(torch.load(f"runs/scale-v1/{mode}-large-s73/final.pt", weights_only=True))
        x = torch.randint(0, 1024, (2, 64), device="cuda")
        pos = torch.arange(64, device="cuda").expand(2, -1)
        full = model(x, pos)[0]
        cache, outputs = None, []
        for chunk in x.split([1, 7, 32, 24], dim=1):
            logits, cache = model.decode(chunk, cache)
            outputs.append(logits)
        torch.testing.assert_close(torch.cat(outputs, 1), full, rtol=2e-4, atol=6e-4)


if __name__ == "__main__":
    check_window()
    check_cache()
    print("Window oracle/gradients and causality and trained cache continuity: OK")
