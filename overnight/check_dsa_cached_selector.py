"""Check cached DSA index ordering, including ties and the causal tail, on CUDA."""
import torch

from dsa_cached_selector import select_last
from dsa_selector import tiled_select


@torch.inference_mode()
def main():
    torch.manual_seed(3296)
    for length in (1, 8, 16, 63, 64, 69, 127, 1024, 2048, 10240):
        for tied in (False, True):
            kwargs = dict(device="cuda", dtype=torch.bfloat16)
            q = torch.randn(2, length, 2, 16, **kwargs)
            keys = torch.randn(2, length+32, 16, **kwargs)
            gates = torch.randn(2, length, 2, **kwargs)
            if tied:
                q.zero_()
            expected = tiled_select(q, keys[:, :length], gates, recent=8)[:, -1]
            actual = select_last(q[:, -1:], keys, gates[:, -1:], length-1)
            if not torch.equal(actual, expected):
                raise AssertionError(f"Different DSA indices at length {length}, tied={tied}")
    print("All 20 cached selections equal the full-prefix indices.")


if __name__ == "__main__":
    main()
