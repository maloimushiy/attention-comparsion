# Public QA, instruction following and distant evidence

The ten QA tasks use 1,252 validation examples, with up to 128 distinct question strings per task. COPA has 100 validation examples. The dataset versions, selected input digest and validation split sizes are in [manifest.json](manifest.json). The prepared questions stay in `runs/overnight/bench/questions.jsonl` on Beleriand and can be recreated.

| Test | What the model receives |
|---|---|
| ARC-Easy and ARC-Challenge | Science question and answer options from each difficulty split |
| OpenBookQA | Science question and options, without supplementary facts |
| SciQ | Support paragraph from the dataset, question and options |
| WinoGrande XL | Sentence with a blank and two possible referents |
| BoolQ | Passage and a yes/no question |
| HellaSwag | Context and possible continuations |
| CommonsenseQA | Commonsense question and options |
| SST-2 | Movie-review excerpt and two sentiment labels |
| COPA | Premise, requested causal direction and two alternatives |

The primary score is the fraction of correct answers when the model chooses the highest-logit letter among the available letters. We shuffle options with a deterministic seed. Qwen uses its chat template and our scratch model uses its own instruction template. A secondary common plain-text prompt ranks complete answer strings, first by mean token log probability and then by improvement relative to a question-free prompt. Published leaderboard protocols differ from these settings. The public validation sets may have appeared in the external pretrained model's data.

The long register asks for a four-digit code as text. It uses 32 independent keys, four depths and five exact tokenizer-measured prompt lengths. Each prompt has a control which replaces the target depot identifier. The same candidate code can occur in unrelated facts. The long-tool test asks for a structured parcel-status lookup, with three available schemas. In each pair a single four-digit fact changes and both completions must select the correct function with exactly the new argument. We place evidence at the end or at three earlier depths. Each length has 24 independent pairs per placement.

The additional free-generation tasks draw 96 prompts each from IFEval and BFCL v3 simple, multiple candidates, and irrelevance. The scorer uses Google's strict prompt-level checker for IFEval. The BFCL-derived checks use Qwen's tagged JSON call, exact function name and values accepted by the supplied possible answers. Optional arguments can be omitted where the reference allows it. The irrelevance check requires a nonempty response without a tool tag or JSON arguments field. Free text is not assessed for helpfulness. A term filter is applied before sampling and predictions retain the source IDs. BFCL here is a local subset and grader. [IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval) · [BFCL data](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard)

Per-example files record predictions, reference IDs and length or scoring metadata. Paired 95% bootstrap intervals describe variability across these examples with weights held fixed. For the counterfactual pair metric, an example is a pair. Scores at different context lengths reuse the same keys.

## Reproduce on Beleriand

From the repository root, with the effdl environment active and a free GPU selected:

```bash
python overnight/bench_data.py runs/overnight/bench
python overnight/bench_chat.py --prepare
python -m pip install --target runs/overnight/bench/deps nltk==3.9.2 absl-py==2.3.1 langdetect==1.0.9 immutabledict==4.2.2
PYTHONPATH=runs/overnight/bench/deps python -m nltk.downloader -d runs/overnight/bench/nltk_data punkt punkt_tab
bash overnight/bench_run.sh qwen base runs/overnight/sft/base
bash overnight/bench_run.sh qwen tuned runs/overnight/sft/base runs/overnight/sft/adapter
python overnight/bench_report.py base tuned
```

The runner skips completed outputs under the same label. Use a fresh label for other weights or protocol changes. To regenerate from-scratch SFT and score its ten choice tasks, see [the SFT protocol](../scratch-sft/PLAN.md).
