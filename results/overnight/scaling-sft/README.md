# Instruction tuning of the six in-house models

Base and SFT evaluation is complete for 6 of 6 models.

Each decoder saw 65,536,000 pretraining tokens from the same FineWeb-Edu and PG-19 stream. The DSA variants branch from matching dense weights and Adam state at 32,768,000 tokens, warm the indexer for 64 steps, then train with sparse routing. SFT used 3,892 unique queries split evenly between the English-language Dolly corpus and the Argilla Distilabel portion of APIGen, 192 validation queries and 384 sealed test queries. With the 4,096-token BPE, one SFT epoch has 2,045,304 input-plus-target tokens and 301,838 assistant targets. The longest SFT training sequence is 1,481 BPE tokens. The separate long-context tests extend to 10,240 tokens. Full and hybrid update all weights. DSA holds its pretrained hard indexer fixed during SFT and updates the decoder weights. The selected epoch minimizes mean source validation NLL. Each test source contains 192 queries.

| Model | Stage / epoch | Dolly NLL ↓ | Dolly F1 ↑ | Tool NLL ↓ | Valid schema | Correct name | Exact arguments | Exact full call | Arguments with gold name |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full-base | pretrain | 2.507 | 0.026 | 2.685 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| full-base | SFT / 3 | 2.169 | 0.201 | 0.247 | 34.9% | 41.1% | 33.3% | 22.4% | 39.6% |
| hybrid-base | pretrain | 2.865 | 0.018 | 3.902 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| hybrid-base | SFT / 2 | 2.647 | 0.137 | 0.667 | 1.6% | 4.2% | 5.7% | 1.0% | 7.8% |
| dsa-base | pretrain | 2.980 | 0.028 | 4.215 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| dsa-base | SFT / 2 | 2.764 | 0.149 | 0.791 | 1.0% | 1.0% | 5.2% | 0.5% | 4.7% |
| full-300m | pretrain | 2.258 | 0.052 | 2.570 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| full-300m | SFT / 2 | 1.951 | 0.229 | 0.226 | 31.2% | 42.2% | 38.0% | 22.4% | 38.0% |
| hybrid-300m | pretrain | 2.667 | 0.028 | 3.519 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| hybrid-300m | SFT / 2 | 2.480 | 0.166 | 0.538 | 4.2% | 8.9% | 10.4% | 2.1% | 12.0% |
| dsa-300m | pretrain | 2.792 | 0.057 | 3.863 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| dsa-300m | SFT / 2 | 2.639 | 0.171 | 0.690 | 0.5% | 0.5% | 5.7% | 0.5% | 8.3% |

## First point of failure in each generated call

Each row contains 192 held-out calls. Read each failure from left to right. An unoffered name can be a misspelling or an invented function. The wrong-values column contains schema-valid calls to the correct function with one or more argument differences.

| Model after SFT | Malformed call | Unoffered name | Wrong offered name | Correct name, invalid schema | Correct name and schema, wrong values | Exact |
|---|---:|---:|---:|---:|---:|---:|
| full-base | 57 | 7 | 49 | 23 | 13 | 43 |
| hybrid-base | 80 | 103 | 1 | 5 | 1 | 2 |
| dsa-base | 91 | 98 | 1 | 1 | 0 | 1 |
| full-300m | 51 | 5 | 55 | 26 | 12 | 43 |
| hybrid-300m | 75 | 91 | 9 | 9 | 4 | 4 |
| dsa-300m | 60 | 131 | 0 | 0 | 0 | 1 |

## Selecting the function by lexical retrieval

The training split supplies the TF–IDF vocabulary. Validation selects the mixture of lexical query-to-schema and nearest-training-query similarity. The selected nearest-query weight is 0 (94/96 validation names correct). The router selected the correct schema for 192/192 test queries. Accordingly, every predicted-name JSON prefix exactly matches a previously generated argument-completion prefix on this split. We verified these prefixes by query ID and rescored complete calls. The reference argument values are never supplied to generation.

| Model after SFT | End-to-end exact / 192 | Routed exact / 192 | Improved | Regressed | Matched difference, 95% query-bootstrap interval |
|---|---:|---:|---:|---:|---:|
| full-base | 43 | 76 | 33 | 0 | +17.2 pp [+12.0, +22.9] |
| hybrid-base | 2 | 15 | 13 | 0 | +6.8 pp [+3.6, +10.4] |
| dsa-base | 1 | 9 | 8 | 0 | +4.2 pp [+1.6, +7.3] |
| full-300m | 43 | 73 | 31 | 1 | +15.6 pp [+10.4, +21.4] |
| hybrid-300m | 4 | 23 | 19 | 0 | +9.9 pp [+6.2, +14.1] |
| dsa-300m | 1 | 16 | 15 | 0 | +7.8 pp [+4.2, +11.5] |

The following CPU stress test expands each three-function menu with reproducibly sampled, nested distractors from 2121 training-catalog function names. The original three function descriptions stay fixed. For an added name with multiple training descriptions we use its highest similarity. The final row offers the entire training catalog plus the supplied test functions. These metrics measure lexical name ranking alone.

| Candidate names | Top 1 / 192 | Top 3 / 192 | Mean reciprocal rank |
|---:|---:|---:|---:|
| 3 | 192 | 192 | 1.000 |
| 8 | 192 | 192 | 1.000 |
| 32 | 188 | 190 | 0.986 |
| 128 | 180 | 189 | 0.961 |
| 2121–2123 | 145 | 165 | 0.821 |

## Where the teacher-forced tool loss comes from

| Model | Stage | JSON wrapper NLL | Function-name NLL | Argument-object NLL | Device |
|---|---|---:|---:|---:|---|
| full-base | base | 3.146 | 1.821 | 2.743 | cpu |
| full-base | sft | 0.005 | 0.144 | 0.398 | cpu |
| hybrid-base | base | 4.669 | 3.129 | 3.782 | cpu |
| hybrid-base | sft | 0.053 | 0.766 | 0.933 | cpu |
| dsa-base | base | 5.170 | 3.246 | 4.067 | cpu |
| dsa-base | sft | 0.053 | 1.184 | 1.018 | cpu |
| full-300m | base | 3.348 | 1.565 | 2.521 | cuda |
| full-300m | sft | 0.009 | 0.121 | 0.366 | cuda |
| hybrid-300m | base | 4.293 | 2.668 | 3.422 | cuda |
| hybrid-300m | sft | 0.039 | 0.512 | 0.788 | cuda |
| dsa-300m | base | 4.700 | 3.179 | 3.680 | cuda |
| dsa-300m | sft | 0.041 | 0.959 | 0.917 | cuda |

Subwords overlapping the name string go to the function-name column. Subwords overlapping the serialized argument object go to the argument column, including keys and punctuation inside that object. The remaining wrapper and EOS form the third group. The CSV records all token counts and the primary GPU NLL for comparison to retrospective CPU measurements.

## DSA greedy decoding with and without a KV cache

The primary DSA tables use a full forward pass at each generated token. On 8 fixed Dolly and 8 fixed tool prompts, the same checkpoint also generated under cached and full-forward BF16 decoding with identical 8-example batches and a 192-token cap. Small numerical differences can change later greedy tokens.

| Model | Stage | Identical completions / 16 | Dolly F1 full / cached | Exact calls full / cached, out of 8 |
|---|---|---:|---:|---:|
| dsa-base | base | 11 | 0.018 / 0.029 | 0 / 0 |
| dsa-base | sft | 7 | 0.087 / 0.100 | 0 / 0 |
| dsa-300m | base | 3 | 0.068 / 0.083 | 0 / 0 |
| dsa-300m | sft | 5 | 0.087 / 0.113 | 0 / 0 |

## General instruction following

| Model | Stage | All IFEval constraints / 32 | Individual constraints / 51 | Truncated / 32 |
|---|---|---:|---:|---:|
| full-base | base | 2 | 7 | 32 |
| full-base | sft | 5 | 11 | 13 |
| hybrid-base | base | 1 | 6 | 32 |
| hybrid-base | sft | 2 | 9 | 18 |
| dsa-base | base | 2 | 7 | 32 |
| dsa-base | sft | 4 | 11 | 10 |
| full-300m | base | 3 | 9 | 32 |
| full-300m | sft | 5 | 12 | 5 |
| hybrid-300m | base | 3 | 10 | 32 |
| hybrid-300m | sft | 4 | 10 | 16 |
| dsa-300m | base | 2 | 7 | 32 |
| dsa-300m | sft | 2 | 8 | 9 |

These are the fixed first 32 IFEval IDs already sampled for the project, evaluated with the official strict checker and up to 512 generated 4k-BPE tokens. The table reports this fixed subset at the stated generation limit.

Exact full calls require the correct name and argument object, parseable JSON and conformance with the offered JSON schema. The separate argument score checks that object even if the generated function name is wrong. The gold-name condition supplies the correct name and the opening JSON syntax before free generation. Every test menu contains three functions, including one matching answer. The scorer evaluates the generated single-turn name and argument text against its reference. The three-option tool menus are simple enough for lexical matching. Of 192 test targets, 160 function names never served as a positive training label. Some names can occur in training distractors. Dolly F1 measures whitespace-token overlap with one reference. Scores use greedy decoding capped at 192 generated tokens.

An exact text-overlap screen replayed the actual 6,400 pretraining steps. It found no held-out prompt overlapping the selected pretraining windows under the 13-word screen, and flagged 7 Dolly and 9 APIGen test prompts against SFT training. Screening includes embedded reference passages and may flag templates. metrics.csv includes comparable results excluding these 16 items. Per-query generated text and score flags are saved beside this report. metrics.csv includes truncation and seen/unseen function names. slices.csv breaks down Dolly by the five source task categories and tool calls by argument shape. sft-comparisons.csv contains matched differences between SFT architectures and sizes, with win/loss counts. paired.json contains paired 95% query-bootstrap intervals, selected epochs, and checkpoint hashes. The selected weights are stored on Beleriand under runs/overnight/scaling-sft/MODE-SCALE/best.pt, with scale base for 27M and 300m for 306M.

Rebuild the instruction data with python overnight/scaling_sft_data.py. It fetches the two pinned datasets and verifies every query against the saved split membership. The two sources are [Argilla APIGen, CC BY 4.0](https://huggingface.co/datasets/argilla/apigen-function-calling) and [Databricks Dolly, CC BY-SA 3.0](https://huggingface.co/datasets/databricks/databricks-dolly-15k).

Run bash overnight/scaling_sft_run.sh MODE SCALE train, then score, from the repository root with PYTHON_BIN and CUDA_VISIBLE_DEVICES set. Run python overnight/scaling_sft_overlap.py with the benchmark overlap dependency and python overnight/scaling_sft_report.py after all six evaluations.
