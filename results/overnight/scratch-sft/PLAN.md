# Full-parameter SFT of the in-house 27M decoder

Take the validation-selected 12.288M-prediction TinyStories checkpoints of both attention types (seed 723). Fine-tune all parameters on the existing disjoint Dolly/APIGen mixture. Use our 4096-entry ByteLevel BPE and one shared plain-text prompt with complete function schemas. Predict only the assistant text and EOS. Fix the data order and three-epoch maximum for both. Choose the epoch with the lowest average of the two source-specific validation losses. Score held-out source losses, free tool-call name and argument exact match, Dolly token overlap and ten public choice tasks before and after fine-tuning. These checkpoints, data, and results are distinct from the larger pretrained Qwen adapter. Retain the negative results.

## Selection under a function schema

As an inference-only diagnostic for the 27M instruction models, restrict the generated function name to the three supplied names, choosing the one with the highest average name-token log probability after the JSON name prefix. Generate the argument object freely afterwards. Check exact complete calls on the same held-out queries and on a menu permutation. The model sees each complete schema and the question. No answer key is used to assemble a completion. This estimates the value of constraining a small model's output.

## Retrieval baseline for a small decoder

After inspecting initial free-generation results, compare a lexical tool selector with the 27M decoder. Fit word and character TF-IDF only on training queries and schemas. Rank the three presented schemas either directly by their text or by nearest training query for each available function (with schema similarity as fallback for unseen names). Pick the blend on the validation split. At test time generate arguments with the fixed chosen name. Report name selection and exact calls, with held-out query IDs and a seen-function breakdown. This is an exploratory, composite system.
