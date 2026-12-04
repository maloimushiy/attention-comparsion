# Night experiments on Beleriand

Starting point is 69ba8d3. The four-layer character LM saw 13,107,200 Shakespeare characters per training run. Model comparisons within that family must use the same seed, training context and target positions.

| Hypothesis | Primary check | Paired control |
|---|---|---|
| The sparse router misses evidence on ordinary text | Shakespeare BPC with original, extended and dense routes | Same weights and targets |
| A larger model learns a more varied text corpus from scratch | Held-out next-token loss of a larger decoder | Same tokens and architecture budget across attention types |
| Assistant-only SFT improves structured calls | Strict held-out tool name and argument match | Same pretrained instruct model before adaptation |
| SFT may sacrifice general instruction/QA quality | Ten public validation subsets, accuracy by task | Identical items, labels, decoder, tokenizer and prompts |
| Short training and the ability to allocate an input of 10k tokens may yield different effective contexts | Address lookup at 1024, 2048, 4096, 8192, 10240 tokens | Same codes and question, distractors, depths balanced, with target removed as control |

Freeze ten evaluation subsets before inspecting model predictions. Seed 20261204. Sample up to 128 distinct rows per task from pinned validation splits. Score the next-token logits for single-token choice labels in the official chat format, with deterministic choice shuffle. This gives a local zero-shot multiple-choice protocol. Compare adapters by paired item deltas; no checkpoint selection on these tasks. For long recall the length is the actual tokenized input including the template. Report allocations, throughput and accuracy separately.

Beleriand RTX A4000s only. GPU 0 for SFT (95 device-minutes), 5 for DSA (55), 6 for scratch (100), 3 for independent checks (up to 50). Use free devices, with a wall deadline of 08:00 Moscow time. Data sources and pins are recorded by the individual loaders. No hosted inference or external publishing of runs.

## Additional generation checks

Before comparing instruction-tuned checkpoints, draw up to 96 examples per BFCL v3 category (simple, multiple candidates, irrelevant) and 96 IFEval prompts, seed 20261204. Record the IDs. For BFCL use the supplied possible answers, strict JSON tool-call grading and a separate abstention rate. For IFEval use Google's strict prompt-level checker with greedy decoding and report truncation. These subsets are additional diagnostics.

## Choice scoring sensitivity

A model trained only to predict stories may not know to emit a choice letter. On the same frozen ten sets, also rank candidate answer strings by average continuation log probability and its change from a question-free prompt (PMI per token). Keep all three scores visible, with the original letter protocol primary. The second protocol is exploratory and was added after the Qwen baseline letter scores were available.

## Counterfactual tool calls at a distance

Hold a parcel-status request, the ordering of three function schemas, distractors, target key and evidence depth fixed. Change only the four-digit depot code in the register. A pair passes if both greedy completions call the correct function with the corresponding code and no extra argument. Contrast distant vs near evidence at 1024, 2048, 4096, 8192 and 10240 actual input tokens. Run 24 pairs per length and location. Report call validity, argument accuracy and pair accuracy separately. Files contain simulated function descriptions and generated strings.
