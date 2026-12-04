# Sources behind the experiment design

* RULER tests retrieval and tracking at tokenizer-defined lengths. Its task generation motivates a smaller controlled lookup with matched missing-evidence trials. Our local task and scores use a different dataset and protocol. [NVIDIA RULER](https://github.com/NVIDIA/RULER)
* The Language Model Evaluation Harness versions its task configurations and distinguishes scoring methods. We pin dataset revisions and labels, preserve per-example output and report our local constrained-answer protocol. [EleutherAI harness](https://github.com/EleutherAI/lm-evaluation-harness)
* Qwen2.5-0.5B-Instruct has a model-card context limit of 32,768 and an official chat template. This makes the same pretrained tokenizer and checkpoint suitable for controlled tests up to 10,240. [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
