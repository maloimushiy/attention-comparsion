# Autoregressive decode on two trained 27M language models

On an RTX A4000 with batch 8 and 10,240 prompt tokens, full attention and the hybrid completed a fresh 64-step request in **593 and 412 ms** respectively (1.44× speedup). Their 8-step request times were 355 and 357 ms. Once the prompt was cached, the hybrid achieved 4.45× the decode throughput with 9.3 MiB of logical cache versus 1,282 MiB for full attention. The benchmark processes spent 8.5 minutes in the measured runs on GPU 5.

![Decode latency and complete request latency](decode.png)

The two 27,300,864-parameter models were trained separately on the same 65,536,000-token stream. Full attention uses native PyTorch SDPA. The hybrid runs sliding-window SDPA on two of eight heads per layer and an existing Triton recurrent-state update on six. Model weights, projections, normalization, vocabulary logits and greedy token selection run at every step. The random prompt IDs are identical for the two architectures within each repeat.

## Decode from an existing prompt cache

Each timing is wall-clock time per autoregressive step across the batch. The table averages the median of 11 blocks in each of two runs. The last column gives the dense-to-hybrid captured latency ratio in each independent run. Values above one favor hybrid. The second run reverses the order of shapes and models and changes the prompts.

| Prompt | Batch | Steps | Eager ms/step, full / hybrid | Graph ms/step, full / hybrid | Aggregate graph tokens/s, full / hybrid | Full / hybrid ratio, run 1 / 2 |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 1 | 8 | 5.02 / 6.74 | 0.72 / 0.82 | 1394 / 1217 | 0.95× / 0.81× |
| 1,024 | 4 | 8 | 5.12 / 6.84 | 0.95 / 0.95 | 4198 / 4201 | 1.07× / 0.94× |
| 1,024 | 8 | 8 | 5.28 / 7.44 | 1.16 / 0.93 | 6905 / 8646 | 1.25× / 1.25× |
| 10,240 | 1 | 8 | 4.67 / 6.70 | 1.15 / 0.77 | 867 / 1298 | 1.50× / 1.50× |
| 10,240 | 4 | 8 | 4.87 / 6.29 | 2.48 / 0.90 | 1612 / 4430 | 2.74× / 2.75× |
| 10,240 | 8 | 8 | 4.74 / 6.35 | 4.18 / 0.94 | 1915 / 8522 | 4.45× / 4.45× |
| 10,240 | 4 | 64 | 5.48 / 7.10 | 2.48 / 0.89 | 1610 / 4500 | 2.79× / 2.80× |
| 10,240 | 8 | 64 | 5.39 / 7.62 | 4.20 / 0.92 | 1905 / 8693 | 4.56× / 4.57× |

## Complete requests from fresh prompt IDs

The eager request builds and consumes its cache directly. The captured request builds the prompt cache, copies its live contents into stable graph addresses and replays the block. Values include generating eight or 64 new tokens after the first token predicted at prefill. Each reported request time averages the two independent five-request medians. Capture is a one-time cost excluded from warmed request latency. The CSV includes per-shape capture and complete setup times.

| Prompt | Batch | Steps | Prefill ms, full / hybrid | Staging ms, full / hybrid | Eager request ms, full / hybrid | Graph request ms, full / hybrid | Full / hybrid graph request ratio, run 1 / 2 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 1 | 8 | 8.05 / 19.03 | 0.32 / 0.34 | 46.33 / 74.04 | 11.72 / 24.49 | 0.48× / 0.48× |
| 1,024 | 4 | 8 | 11.56 / 22.18 | 0.47 / 0.34 | 45.85 / 73.34 | 19.88 / 30.19 | 0.68× / 0.64× |
| 1,024 | 8 | 8 | 21.51 / 42.34 | 0.83 / 0.39 | 46.81 / 83.32 | 31.59 / 50.19 | 0.62× / 0.63× |
| 10,240 | 1 | 8 | 41.64 / 52.70 | 1.01 / 0.33 | 61.67 / 83.69 | 51.86 / 59.40 | 0.87× / 0.87× |
| 10,240 | 4 | 8 | 156.32 / 199.38 | 3.65 / 0.39 | 178.76 / 232.26 | 180.23 / 207.30 | 0.87× / 0.87× |
| 10,240 | 8 | 8 | 312.52 / 393.89 | 7.18 / 0.31 | 347.49 / 426.91 | 352.87 / 402.33 | 0.87× / 0.88× |
| 10,240 | 4 | 64 | 157.34 / 199.93 | 3.67 / 0.35 | 483.70 / 643.56 | 320.67 / 259.46 | 1.24× / 1.23× |
| 10,240 | 8 | 64 | 314.99 / 394.81 | 7.19 / 0.40 | 637.73 / 826.42 | 591.33 / 456.12 | 1.29× / 1.30× |

## Memory

The logical cache includes RoPE tables, keys, values and recurrent state where present. Allocated peaks are the larger peak of the two repeats and count model and transient tensors. Captured requests include both their static cache and the newly prefilled cache during staging. CUDA allocator reservation is recorded separately in the CSV.

| Prompt | Batch | Steps | Logical cache MiB, full / hybrid | Eager request peak MiB, full / hybrid | Graph request peak MiB, full / hybrid |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 1 | 8 | 16.3 / 1.1 | 207 / 178 | 238 / 189 |
| 1,024 | 4 | 8 | 64.6 / 4.2 | 291 / 227 | 364 / 243 |
| 1,024 | 8 | 8 | 129.1 / 8.2 | 419 / 298 | 557 / 321 |
| 10,240 | 1 | 8 | 161.4 / 2.3 | 484 / 344 | 655 / 357 |
| 10,240 | 4 | 8 | 641.8 / 5.3 | 1,582 / 993 | 2,232 / 1,010 |
| 10,240 | 8 | 8 | 1,282.3 / 9.3 | 3,039 / 1,854 | 4,330 / 1,878 |
| 10,240 | 4 | 64 | 645.3 / 5.3 | 1,543 / 935 | 2,197 / 952 |
| 10,240 | 8 | 64 | 1,289.3 / 9.4 | 2,980 / 1,788 | 4,277 / 1,812 |

## Reusing positive keys and their block updates during hybrid prefill

Canonical hybrid inference computes the positive keys and each 64-token block’s KᵀV matrix once for causal attention and again to initialize the next-token recurrent cache. The candidate constructs the same final state from the already calculated features and matrices. Both implementations retain the same local-attention function. Each prefill and full-request result here uses five synchronized samples and two input seeds; the second run reverses method order.

| Prompt | Batch | Prefill ms, canonical / reuse | Prefill speedup, run 1 / 2 | Eight-step graph request ms, canonical / reuse |
|---:|---:|---:|---:|---:|
| 1,024 | 1 | 16.41 / 14.74 | 1.12× / 1.11× | 23.93 / 21.99 |
| 1,024 | 4 | 22.62 / 20.18 | 1.14× / 1.10× | 29.30 / 27.15 |
| 1,024 | 8 | 42.30 / 38.37 | 1.10× / 1.10× | 50.08 / 46.14 |
| 10,240 | 1 | 52.89 / 47.86 | 1.11× / 1.10× | 59.23 / 54.28 |
| 10,240 | 4 | 199.39 / 180.15 | 1.11× / 1.11× | 207.23 / 188.07 |
| 10,240 | 8 | 394.09 / 355.79 | 1.11× / 1.11× | 401.86 / 363.93 |

## Optimized complete requests

On two screening seeds, retain a prefill variant only if its prefill and continuation logit mean absolute errors stay within 0.001 and all greedy tokens match the canonical implementation across 18 prompt batches. Choose the fastest qualified variant by mean of the four long-prefill medians. Time seven complete requests per shape and architecture on each of two new seeds, with reversed order in the second run. Full attention retains the native dense SDPA implementation and both use the same CUDA Graph and staging policy.

| Hybrid prefill variant | Passing batches / 18 | All generated tokens matching | Worst prefill / final logit MAE |
|---|---:|---:|---:|
| reuse | 18 | 512/512 | 0.00000 / 0.00000 |
| no_empty_pad | 18 | 512/512 | 0.00000 / 0.00000 |
| fused_window | 0 | 500/512 | 0.01616 / 1.38650 |

The selected hybrid implementation is `no_empty_pad`. The no-empty-padding variant reuses aligned input tensors directly. The fused-window candidate additionally replaces the local sliding attention with the repository’s existing Triton kernel.

| Batch | Steps after 10,240 prompt tokens | Full ms, run 1 / 2 | Hybrid ms, run 1 / 2 | Full / hybrid ratio, run 1 / 2 | Peak allocated MiB, full / hybrid |
|---:|---:|---:|---:|---:|---:|
| 4 | 8 | 181.5 / 181.8 | 184.6 / 185.0 | 0.98× / 0.98× | 2,288 / 969 |
| 4 | 64 | 321.2 / 321.0 | 236.6 / 237.0 | 1.36× / 1.35× | 2,262 / 937 |
| 8 | 8 | 354.5 / 355.8 | 357.2 / 357.6 | 0.99× / 0.99× | 4,353 / 1,724 |
| 8 | 64 | 592.4 / 592.8 | 411.7 / 411.5 | 1.44× / 1.44× | 4,334 / 1,692 |

## Correctness and operation

Captured replay reproduced 7,808/7,808 eager greedy tokens over 64 prompt batches. Maximum observed final-logit absolute error was 0. Both the captured prompt and an independent new prompt are checked for every shape. Reused-prefill validation covers 18 prompt batches, including six short cases at lengths 1, 17, 63, 64, 65 and 777. The maximum final-logit error is 0, and the maximum recurrent-state element error is 0.

Both architectures capture the same eager autoregressive loop. A graph specializes to the batch size, prefix length and generation count. It accepts different token IDs at those shapes. The timed requests generate a fixed number of tokens with no EOS early exit. Timing includes GPU synchronization at block boundaries. Cold graph setup includes creation of static buffers and side-stream warmup. A serving system can amortize it over subsequent requests to the same shape. [PyTorch CUDA Graphs design](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/).

Use one static block per in-flight request. The captured output aliases its reusable storage, so clone it when retaining responses across calls. On a separate prompt batch with the same shape, the token selected at prefill plus 63 replayed steps produce 64 continuation tokens.

```python
from regimes_decode import StaticBlock
from regimes_decode_prefill import shared_prefill
from scratch_lm import load_gpt
import torch

model = load_gpt('runs/overnight-scaling/hybrid-base-s723/step-006400.pt', 'cuda').bfloat16()
with torch.inference_mode():
    graph = StaticBlock(model, example_ids, steps=63)
    logits, cache = shared_prefill(model, new_ids, new_ids.size(1) + 63, avoid_empty_pad=True)
    first = logits.argmax(-1, keepdim=True)
    graph.stage(logits, cache)
    following, _ = graph.replay()
    continuation = torch.cat((first, following), dim=1)
```

### Reproduce on Beleriand

Run from the repository root with the pretraining weights under `runs/overnight-scaling`. Both independent runs and the prefill ablation use GPU 5.

```bash
export CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=2
for i in 1 2; do
  python overnight/regimes_decode.py --pass-id "$i" --output "results/attention-regimes/decode/pass-$i.json"
  python overnight/regimes_decode.py --pass-id "$i" --steps 64 --contexts 10240 --batches 4 8 --output "results/attention-regimes/decode/long-$i.json"
done
python overnight/regimes_decode_prefill.py --output results/attention-regimes/decode/prefill-reuse.json
python overnight/regimes_decode_integrate.py --output results/attention-regimes/decode/integration.json
python overnight/regimes_decode_report.py
```

Raw JSON retains each synchronized timing, input seed, software version, checkpoint hashes and parity results. `timings.csv` contains the per-run medians and memory peaks.
