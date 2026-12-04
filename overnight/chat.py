"""Generate one response with an in-house decoder or a Qwen checkpoint."""
import argparse
import json
import math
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
        from scratch_lm import GPT
        checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
        tok = Tokenizer.from_file(str(args.tokenizer))
        model = GPT(checkpoint["mode"]).cuda().eval()
        model.load_state_dict(checkpoint["model"])
        prefix = ("Available functions:\n" + json.dumps(tools, ensure_ascii=False, separators=(",", ":")) +
                  "\n") if tools else ""
        ids = tok.encode(f"{prefix}Question: {args.prompt}\nAnswer:\n").ids
        if len(ids) + args.max_new > 10240:
            raise ValueError("Prompt plus generation exceeds the 10240-token experiment length")
        start = len(ids)
        for _ in range(args.max_new):
            width = math.ceil(len(ids) / 64) * 64
            inputs = torch.tensor(ids + [0] * (width-len(ids)), device="cuda").unsqueeze(0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                token = int(model(inputs)[0,len(ids)-1].argmax())
            if token == 0:
                break
            ids.append(token)
        return tok.decode(ids[start:])
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.weights, torch_dtype=torch.bfloat16,
                                                 local_files_only=True, attn_implementation="sdpa").cuda().eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload().eval()
    ids = tokenizer.apply_chat_template([dict(role="user",content=args.prompt)], tools=tools or None,
                                        add_generation_prompt=True, return_tensors="pt").cuda()
    if ids.shape[1] + args.max_new > model.config.max_position_embeddings:
        raise ValueError("Prompt plus generation exceeds the model's positional limit")
    answer = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=args.max_new,
                            do_sample=False, pad_token_id=tokenizer.pad_token_id)
    return tokenizer.decode(answer[0,ids.shape[1]:], skip_special_tokens=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=("scratch","qwen"), required=True)
    p.add_argument("--weights", type=Path, required=True, help="Scratch .pt file or Qwen model directory")
    p.add_argument("--tokenizer", type=Path, default=Path("results/overnight/scratch/tokenizer.json"))
    p.add_argument("--adapter", type=Path, help="Optional Qwen LoRA adapter")
    p.add_argument("--tools", type=Path, help="JSON file of OpenAI-style tool definitions")
    p.add_argument("--max-new", type=int, default=96)
    p.add_argument("prompt")
    args = p.parse_args()
    if args.max_new <= 0 or (args.arch == "scratch" and args.adapter):
        p.error("Use a positive generation length and pass --adapter only for Qwen")
    print(generate(args))
