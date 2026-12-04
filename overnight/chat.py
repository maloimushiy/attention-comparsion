"""Generate one response with an in-house decoder or a Qwen checkpoint."""
import argparse
import json
from pathlib import Path

import torch


def tool_schemas(path):
    if path is None:
        return []
    schemas = json.loads(path.read_text())
    if not isinstance(schemas, list) or not all(isinstance(s, dict) and s.get("type") == "function"
                                               and isinstance(s.get("function"), dict) for s in schemas):
        raise ValueError("Expected a JSON array of function schemas")
    return schemas


@torch.inference_mode()
def generate(args):
    tools = tool_schemas(args.tools)
    if args.arch == "scratch":
        from tokenizers import Tokenizer
        from scratch_lm import load_gpt
        from scratch_sample import generate as generate_text
        tok = Tokenizer.from_file(str(args.tokenizer))
        model = load_gpt(args.weights, device=args.device)
        prefix = ("Available functions:\n" + json.dumps(tools, ensure_ascii=False, separators=(",", ":")) +
                  "\n") if tools else ""
        prompt = f"{prefix}Question: {args.prompt}\nAnswer:\n"
        input_ids = tok.encode(prompt).ids
        if len(input_ids) + args.max_new > 10240:
            raise ValueError("Prompt plus generation exceeds the 10240-token experiment length")
        if getattr(args, "scratch_decoder", "reference") == "sparse-graph":
            if args.device != "cuda" or model.mode != "dsa":
                raise ValueError("The sparse graph requires a DSA checkpoint on CUDA")
            from regimes_dsa_generate import generate_ids
            ids = torch.tensor([input_ids],device="cuda")
            output = generate_ids(model.bfloat16(), ids, args.max_new, tok.token_to_id("<|endoftext|>"))
            return tok.decode(output)
        full = generate_text(model, tok, prompt, torch.device(args.device), args.max_new, 10240, 0, 0)
        return full.removeprefix(tok.decode(input_ids))
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.weights, torch_dtype=torch.bfloat16 if args.device == "cuda" else torch.float32,
                                                 local_files_only=True, attn_implementation="sdpa").to(args.device).eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload().eval()
    ids = tokenizer.apply_chat_template([dict(role="user",content=args.prompt)], tools=tools or None,
                                        add_generation_prompt=True, return_tensors="pt").to(args.device)
    if ids.shape[1] + args.max_new > model.config.max_position_embeddings:
        raise ValueError("Prompt plus generation exceeds the model's positional limit")
    answer = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=args.max_new,
                            do_sample=False, pad_token_id=tokenizer.pad_token_id)
    return tokenizer.decode(answer[0,ids.shape[1]:], skip_special_tokens=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=("scratch","qwen"), required=True)
    p.add_argument("--device", choices=("cuda","cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--scratch-decoder", choices=("reference", "sparse-graph"), default="reference",
                   help="Use a reusable BF16 CUDA graph for cached DSA inference")
    p.add_argument("--weights", type=Path, required=True, help="Scratch .pt file or Qwen model directory")
    p.add_argument("--tokenizer", type=Path, default=Path("results/overnight/scratch/tokenizer.json"))
    p.add_argument("--adapter", type=Path, help="Optional Qwen LoRA adapter")
    p.add_argument("--tools", type=Path, help="JSON file of OpenAI-style tool definitions")
    p.add_argument("--max-new", type=int, default=96)
    p.add_argument("prompt")
    args = p.parse_args()
    if args.max_new <= 0 or (args.arch == "scratch" and args.adapter):
        p.error("Use a positive generation length and pass --adapter only for Qwen")
    if args.arch != "scratch" and args.scratch_decoder != "reference":
        p.error("--scratch-decoder sparse-graph needs --arch scratch")
    print(generate(args))
