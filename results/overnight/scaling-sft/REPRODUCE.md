# Reproduce native instruction tuning

Run from the repository root with Python 3.12. The six experiments load their matched, in-house 6,400-step parent from runs/overnight-scaling. The tokenizer is results/overnight/scratch/tokenizer.json. The experiments used PyTorch 2.8.0+cu128, Triton 3.4.0 and BF16. The data builder verifies both pinned public source files and reconstructs the frozen input order.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install tokenizers==0.21.4 jsonschema==4.26.0 pyarrow==25.0.1 requests==2.34.2 numpy==2.4.2
python overnight/scaling_sft_data.py
python overnight/scaling_sft_ifeval.py --prepare
python -m pip install --target runs/overnight/bench/deps absl-py==2.3.1 immutabledict==4.2.2 langdetect==1.0.9 nltk==3.9.2
PYTHONPATH=runs/overnight/bench/deps python -m nltk.downloader -d runs/overnight/bench/nltk_data punkt punkt_tab
```

The benchmark preparation command obtains the pinned Google IFEval data and reference grader. Fit and score any one checkpoint using full, hybrid or dsa, and base or 300m. Set CUDA_VISIBLE_DEVICES to an allocated GPU.

```bash
export CUDA_VISIBLE_DEVICES=0
export PYTHON_BIN=python
bash overnight/scaling_sft_run.sh full base train
bash overnight/scaling_sft_run.sh full base score
```

Independent GPUs can score the parent and selected weights concurrently. Set `SFT_SCORE_STAGE=base` or `SFT_SCORE_STAGE=sft` for each corresponding score command. The parent stage can run during training. Each stage has its own output files, lock and model/test provenance check. DSA uses full forward recomputation for the primary scores. A separate 16-query audit at each DSA checkpoint compares complete greedy answers between full forward and cached decoding under BF16.

Training saves a resumable state after each intermediate epoch, picks the best validation epoch including the parent, and checks its SHA-256 before reusing a complete run. The selected `best.pt` is available under `runs/overnight/scaling-sft/MODE-SCALE/`. The `MODE-SCALE-sft-ready` marker contains its SHA-256. Load it directly for an ordinary prompt or pass a JSON array of function schemas with `--tools`.

```bash
python overnight/chat.py --arch scratch --weights runs/overnight/scaling-sft/full-base/best.pt --device cpu --max-new 64 "Name a city in France."
```

The primary JSON tool metric grades a single generated object. The gold-name condition supplies the correct function name in the prefix and grades the newly generated arguments. Dolly word F1 uses lowercased whitespace tokens and one reference. Google IFEval uses the public strict checker on 32 IDs and 51 constraints. Per-query outputs, decode caps, truncation counts, chosen epochs, pretraining and selected-weight hashes are available beside the report. Batches accumulate the same eight example targets per optimizer step; microbatch size can differ with available memory.

To reproduce the overlap screen on the actual training windows and regenerate report tables, run the following after the base and SFT scores exist.

```bash
python -m pip install --target runs/overnight/bench/overlap-deps pyahocorasick
PYTHONPATH=runs/overnight/bench/overlap-deps python overnight/scaling_sft_overlap.py
python -m pip install --target runs/overnight/bench/sklearn scikit-learn==1.7.2
PYTHONPATH=runs/overnight/bench/sklearn python overnight/scaling_sft_router.py
python overnight/scaling_sft_report.py
```

Data attribution is available from the maintainers. [Databricks Dolly 15k, CC BY-SA 3.0](https://huggingface.co/datasets/databricks/databricks-dolly-15k). [Argilla APIGen, CC BY 4.0](https://huggingface.co/datasets/argilla/apigen-function-calling). [Google IFEval](https://huggingface.co/datasets/google/IFEval).
