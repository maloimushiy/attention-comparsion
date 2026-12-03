"""Small CPU checks for training semantics, independent of GPU benchmarks."""
import torch
from recall_model import RecallModel, linear_attention
from linear_decode import torch_step


def check_linear(decay):
    torch.manual_seed(4)
    q, k, v = [torch.randn(2, 2, 12, 4, requires_grad=True) for _ in range(3)]
    y = linear_attention(q, k, v, decay, chunk=4)
    state = torch.zeros(2, 2, 4, 5)
    ref = []
    for t in range(q.shape[2]):
        token, state = torch_step(q[:, :, t], k[:, :, t], v[:, :, t], state, decay)
        ref.append(token)
    expected = torch.stack(ref, dim=2)
    torch.testing.assert_close(y, expected, rtol=2e-5, atol=2e-6)
    probe = torch.randn_like(y)
    actual_grad = torch.autograd.grad((y*probe).sum(), (q, k, v))
    reference_grad = torch.autograd.grad((expected*probe).sum(), (q, k, v))
    for computed, reference in zip(actual_grad, reference_grad):
        torch.testing.assert_close(computed, reference, rtol=3e-5, atol=3e-6)


def check_sharp():
    torch.manual_seed(7)
    q, k, v = torch.randn(3, 2, 2, 12, 4)
    output = linear_attention(q, k, v, 1., chunk=4, sharp=True)
    q, k = [(8 * torch.nn.functional.normalize(x, dim=-1)).softmax(-1) for x in (q, k)]
    weights = (q @ k.transpose(-2, -1)).tril()
    expected = (weights @ v) / weights.sum(-1, keepdim=True).clamp_min(1e-6)
    torch.testing.assert_close(output, expected)


def check_model(mode):
    torch.manual_seed(4)
    model = RecallModel(mode)
    x = torch.randint(0, 1024, (2, 64))
    pos = torch.tensor([[0, 13, 30], [0, 13, 30]])
    logits, aux = model(x, pos)
    if mode == "dsa":
        aux.backward()
        for block in model.blocks:
            assert block.index_query.weight.grad.norm() > 0
    x[:, 31:] = (x[:, 31:] + 1) % 1024
    torch.testing.assert_close(logits, model(x, pos)[0])


if __name__ == "__main__":
    for coefficient in (1., 0.99):
        check_linear(coefficient)
    check_sharp()
    for mode in ("linear", "decay", "dsa", "sharp"):
        check_model(mode)
    print("Forward, gradients, prefix causality, indexer gradients: OK")
