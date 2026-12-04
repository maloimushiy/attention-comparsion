"""Assistant-only instruction tuning and held-out evaluation of a scratch decoder."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import jsonschema
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from scratch_lm import load_gpt, save

DATA = Path("runs/overnight/sft/data")
OUTPUT = Path("results/overnight/scratch-sft")
RUN = Path("runs/overnight/scratch-sft")
EOS = 0


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def encode(row, tokenizer):
    schema = ""
    if row["source"] == "tools":
        schema = "Available functions:\n" + json.dumps(row["tools"], ensure_ascii=False, separators=(",", ":")) + "\n"
        text = json.dumps(row["answer"], ensure_ascii=False, separators=(",", ":"))
    else:
        text = row["answer"]
    pre = tokenizer.encode(f'{schema}Question: {row["query"]}\nAnswer:\n').ids
    ans = tokenizer.encode(text).ids + [EOS]
    assert pre and ans and len(pre) + len(ans) <= 8192
    return dict(pre=pre, ans=ans, row=row)


def batches(data, batch, seed=None):
    if seed is None:
        data = sorted(data, key=lambda x: len(x["pre"]) + len(x["ans"]))
    else:
        rng = random.Random(seed)
        data = list(data)
        rng.shuffle(data)
        # Bucket nearby lengths to reduce padding, then shuffle the batch order.
        data = [item for i in range(0, len(data), 96) for item in
                sorted(data[i:i+96], key=lambda x: len(x["pre"]) + len(x["ans"]))]
    groups = [data[i:i+batch] for i in range(0, len(data), batch)]
    if seed is not None:
        rng.shuffle(groups)
    return groups


def loss_batch(model, group, train, *, token_losses=False):
    seqs = [x["pre"] + x["ans"] for x in group]
    width = math.ceil((max(map(len, seqs)) - 1) / 64) * 64
    inputs = torch.full((len(group), width), EOS, dtype=torch.long)
    # Right padding follows the gold answer; the causal mask protects all targets.
    max_ans = max(len(row["ans"]) for row in group)
    positions = torch.zeros(len(group), max_ans, dtype=torch.long)
    labels = torch.full_like(positions, -100)
    for i, (row, ids) in enumerate(zip(group, seqs)):
        inputs[i, :len(ids)-1] = torch.tensor(ids[:-1])
        start = len(row["pre"]) - 1
        size = len(row["ans"])
        positions[i, :size] = torch.arange(start, start + size)
        labels[i, :size] = torch.tensor(row["ans"])
    device = next(model.parameters()).device
    with torch.autocast(device.type, dtype=torch.bfloat16):
        logits = model(inputs.to(device), positions=positions.to(device))
        if train:
            return F.cross_entropy(logits.flatten(0, 1), labels.to(device).flatten())
        loss = F.cross_entropy(logits.flatten(0, 1), labels.to(device).flatten(), reduction="none")
    loss = loss.reshape_as(labels)
    if token_losses:
        return loss.cpu()
    return loss.sum(-1).cpu().tolist()


@torch.inference_mode()
def check_assistant_loss(model, split):
    # Compare masked readout and unequal microbatches to standard shifted loss.
    rows = [next(x for x in split if x["row"]["source"] == src and len(x["pre"]) + len(x["ans"]) < 700)
            for src in ("dolly", "tools")]
    seqs = [x["pre"] + x["ans"] for x in rows]
    width = math.ceil((max(map(len, seqs))-1)/64)*64
    inputs = torch.full((len(rows),width), EOS, device="cuda", dtype=torch.long)
    labels = torch.full_like(inputs,-100)
    for i, (x, seq) in enumerate(zip(rows,seqs)):
        inputs[i,:len(seq)-1] = torch.tensor(seq[:-1],device="cuda")
        labels[i,len(x["pre"])-1:len(seq)-1] = torch.tensor(x["ans"],device="cuda")
    model.eval()
    targets = sum(len(x["ans"]) for x in rows)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        logits = model(inputs)
        dense = F.cross_entropy(logits.flatten(0,1), labels.flatten())
        weighted = sum(F.cross_entropy(logits[i],labels[i])*len(x["ans"])/targets
                       for i,x in enumerate(rows))
    compact = loss_batch(model,rows,True)
    independent = sum(loss_batch(model,[x],True)*len(x["ans"])/targets for x in rows)
    torch.testing.assert_close(compact,dense,atol=.015,rtol=.005)
    torch.testing.assert_close(weighted,dense,atol=2e-6,rtol=5e-6)
    if not torch.isfinite(independent):
        raise ValueError("nonfinite microbatch check")
    return dict(dense=float(dense), compact=float(compact),
                identical_logits_weighted=float(weighted), microbatch_weighted=float(independent))


@torch.inference_mode()
def evaluate_details(model, split, batch_size=8, roles=None):
    model.eval()
    totals, counts = Counter(), Counter()
    piece_sums = torch.zeros(3,dtype=torch.float64)
    piece_counts = torch.zeros(3,dtype=torch.int64)
    for group in batches(split, batch_size):
        losses = loss_batch(model, group, False, token_losses=roles is not None)
        per_example = losses.sum(-1).tolist() if roles is not None else losses
        for i, (ex, loss) in enumerate(zip(group, per_example)):
            row = ex["row"]
            totals[row["source"]] += loss
            counts[row["source"]] += len(ex["ans"])
            if roles is not None and row["source"] == "tools":
                tags = torch.tensor(roles[row["id"]], dtype=torch.long)
                if len(tags) != len(ex["ans"]):
                    raise ValueError("tool part alignment differs from gold tokens")
                piece_sums += torch.bincount(tags, weights=losses[i,:len(tags)].double(), minlength=3)
                piece_counts += torch.bincount(tags, minlength=3)
    nll = {k: totals[k] / counts[k] for k in sorted(counts)}
    if roles is None:
        return nll, None
    from scaling_sft_segments import result
    return nll, result(piece_sums.tolist(), piece_counts.tolist())


def evaluate(model, split, batch_size=8):
    return evaluate_details(model,split,batch_size)[0]


def token_f1(a, b):
    a, b = Counter(a.lower().split()), Counter(b.lower().split())
    return 2 * sum((a & b).values()) / max(1, a.total() + b.total())


def reference_decode(model, group, cap):
    # Right pad, gather the logit at each actual prefix end. Each generated
    # token is written directly after its own prefix before the next step.
    positions = torch.tensor([len(ex["pre"]) for ex in group], device="cuda")
    width = math.ceil((int(positions.max()) + cap) / 64) * 64
    ids = torch.zeros(len(group), width, dtype=torch.long, device="cuda")
    generated = torch.zeros(len(group), cap, dtype=torch.long, device="cuda")
    for i, ex in enumerate(group):
        ids[i, :len(ex["pre"])] = torch.tensor(ex["pre"], device="cuda")
    done = torch.zeros(len(group), dtype=torch.bool, device="cuda")
    indices = torch.arange(len(group), device="cuda")
    for step in range(cap):
        used = math.ceil(int(positions.max()) / 64) * 64
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(ids[:, :used], positions=(positions - 1)[:, None])[:, 0]
        next_ids = torch.where(done, EOS, logits.argmax(-1))
        ids[indices, positions] = next_ids
        generated[:, step] = next_ids
        positions += 1
        done |= next_ids == EOS
        if done.all():
            break
    return generated


def score_call(answer, row):
    def no_duplicate_keys(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate key")
        return obj
    try:
        obj = json.loads(answer, object_pairs_hook=no_duplicate_keys)
    except (ValueError, RecursionError):
        obj = None
    valid = (isinstance(obj, dict) and set(obj) == {"name","arguments"}
             and isinstance(obj.get("name"), str) and isinstance(obj.get("arguments"), dict))
    name = obj["name"] if valid else ""
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in row["tools"]}
    schema_ok = False
    if name in schemas:
        try:
            jsonschema.validate(obj["arguments"], schemas[name])
            schema_ok = True
        except (jsonschema.ValidationError, jsonschema.SchemaError):
            pass
    argmatch = valid and json.dumps(obj["arguments"],sort_keys=True) == json.dumps(row["answer"]["arguments"],sort_keys=True)
    name_match = valid and name == row["answer"]["name"]
    return dict(valid=int(valid), offered=int(name in schemas), schema=int(schema_ok), name=int(name_match),
                arguments=int(argmatch), exact=int(name_match and argmatch and schema_ok))


@torch.inference_mode()
def generation(model, tokenizer, split, batch_size=12, decoder="reference", cap=96):
    model.eval()
    all_rows = []
    if decoder == "cache":
        from scratch_sft_cache import cached_decode
    order = sorted(split, key=lambda x: len(x["pre"]))
    for i in range(0, len(order), batch_size):
        group = order[i:i+batch_size]
        generated = cached_decode(model, group, cap) if decoder == "cache" else reference_decode(model, group, cap)
        for ex, tokens in zip(group, generated.tolist()):
            truncated = EOS not in tokens
            answer = tokenizer.decode(tokens[:tokens.index(EOS)] if not truncated else tokens)
            answer = ex.get("forced_text", "") + answer
            row = ex["row"]
            result = dict(id=row["id"], source=row["source"], completion=answer, truncated=int(truncated))
            if row["source"] == "tools":
                result.update(score_call(answer, row))
            else:
                result["word_f1"] = token_f1(answer, row["answer"])
            all_rows.append(result)
    return all_rows


@torch.inference_mode()
def qa(model, tokenizer):
    questions = [json.loads(x) for x in Path("runs/overnight/bench/questions.jsonl").read_text().splitlines()]
    tokens = [tokenizer.encode(c).ids for c in "ABCDEF"]
    assert all(len(entry) == 1 for entry in tokens)
    tokens = [entry[0] for entry in tokens]
    records = []
    for start in range(0, len(questions), 12):
        rows = questions[start:start+12]
        prompts = []
        for r in rows:
            choices = "\n".join(f"{letter}. {text}" for letter, text in zip("ABCDEF", r["choices"]))
            prompts.append(tokenizer.encode(f'Question: {r["question"]}\n{choices}\nRespond with the letter of the correct option.\nAnswer:\n').ids)
        width = math.ceil(max(map(len, prompts)) / 64) * 64
        ids = torch.zeros(len(rows), width, device="cuda", dtype=torch.long)
        for i, item in enumerate(prompts):
            ids[i, :len(item)] = torch.tensor(item, device="cuda")
        pos = torch.tensor([len(x)-1 for x in prompts], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scores = model(ids)[torch.arange(len(rows), device="cuda"), pos][:, tokens].float().cpu()
        for row, logits in zip(rows, scores):
            pred = int(logits[:len(row["choices"])].argmax())
            records.append(dict(task=row["task"], idx=row["idx"], gold=row["gold"], guess=pred, correct=int(pred==row["gold"])))
    return records


def write_jsonl(path, rows):
    temp = path.with_suffix(".partial")
    temp.write_text("".join(json.dumps(x) + "\n" for x in rows))
    temp.replace(path)


def predictions_for_stage(model, tokenizer, examples, path, state_dir, recipe, args, reuse):
    """Reuse an atomic, complete output only with its matching recipe and digest."""
    note = state_dir / f"{path.stem}.digest.json"
    if reuse and path.exists() and note.exists():
        saved = json.loads(note.read_text())
        if saved["recipe"] == recipe:
            if digest(path) != saved["sha256"]:
                raise ValueError(f"prediction digest differs for {path}")
            rows = [json.loads(line) for line in path.open()]
            expected = {x["row"]["id"] for x in examples}
            if {r["id"] for r in rows} != expected or len(rows) != len(expected):
                raise ValueError(f"incomplete prediction IDs in {path}")
            return rows
    rows = generation(model, tokenizer, examples, args.generation_batch, args.decoder, args.decode_cap)
    write_jsonl(path, rows)
    tmp = note.with_suffix(".partial")
    tmp.write_text(json.dumps({"recipe":recipe, "sha256":digest(path)}))
    tmp.replace(note)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--name", required=True)
    p.add_argument("--phase", choices=["train", "score"], required=True)
    p.add_argument("--score-stage", choices=["both", "base", "sft"], default="both")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--microbatch", type=int, default=8)
    p.add_argument("--eval-batch", type=int, default=8)
    p.add_argument("--generation-batch", type=int, default=12)
    p.add_argument("--decoder", choices=["reference", "cache"], default="reference")
    p.add_argument("--decode-cap", type=int, default=96)
    p.add_argument("--checkpoint-from-length", type=int)
    p.add_argument("--require-pretrain-step", type=int)
    p.add_argument("--skip-qa", action="store_true")
    p.add_argument("--ifeval-ids", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--oracle-arguments", action="store_true")
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--run-root", type=Path, default=RUN)
    p.add_argument("--output", type=Path, default=OUTPUT)
    args = p.parse_args()
    if not 1 <= args.microbatch <= 8 or min(args.epochs, args.eval_batch, args.generation_batch, args.decode_cap) <= 0:
        p.error("invalid batch size, epoch count, or prediction limit")
    memory_limit = os.environ.get("SFT_GPU_MEMORY_FRACTION")
    if memory_limit:
        torch.cuda.set_per_process_memory_fraction(float(memory_limit), 0)
    torch.manual_seed(427)
    out = args.run_root / args.name
    out.mkdir(exist_ok=True, parents=True)
    args.output.mkdir(exist_ok=True, parents=True)
    versions = ("base", "sft") if args.score_stage == "both" else (args.score_stage,)
    locks = []
    def lock_file(filename, operation):
        handle = (out / filename).open("a")
        fcntl.flock(handle, operation | fcntl.LOCK_NB)
        locks.append(handle)
    if args.phase == "train":
        lock_file(".sft.lock", fcntl.LOCK_EX)
    else:
        if "sft" in versions:
            lock_file(".sft.lock", fcntl.LOCK_SH)
        for version in versions:
            lock_file(f".score-{version}.lock", fcntl.LOCK_EX)
    tokenizer = Tokenizer.from_file("results/overnight/scratch/tokenizer.json")
    state = torch.load(args.base, map_location="cpu", mmap=True)
    if args.require_pretrain_step is not None and state["step"] != args.require_pretrain_step:
        raise ValueError(f"checkpoint at {state['step']} differs from required {args.require_pretrain_step}")
    pretrain_sha = digest(args.base)
    source_files = ["scratch_lm.py", "scratch_sft.py", "scratch_sft_cache.py", "scratch_cache.py", "scaling_sft_segments.py"]
    if state["mode"] == "dsa":
        source_files += ["dsa_attention.py", "dsa_grad.py", "dsa_selector.py"]
    source_hashes = {name:digest(Path(__file__).with_name(name)) for name in source_files
                     if Path(__file__).with_name(name).exists()}
    model = load_gpt(state, device="cuda")
    model.checkpoint_from_length = args.checkpoint_from_length
    frozen_router = 0
    if state["mode"] == "dsa":
        for name, param in model.named_parameters():
            if ".indexer." in name:
                param.requires_grad_(False)
                frozen_router += param.numel()
        if not frozen_router:
            raise ValueError("DSA checkpoint does not expose a pretrained indexer")
    checkpoint_fields = dict(mode=state["mode"], scale=state.get("scale", "base"), base_sha256=pretrain_sha, base_step=state["step"])
    splits = {}
    for split in (["train", "val"] if args.phase == "train" else ["test"]):
        splits[split] = [encode(json.loads(s), tokenizer) for s in (args.data / f"{split}.jsonl").read_text().splitlines()]
    if args.phase == "train":
        fingerprint = dict(base=pretrain_sha, epochs=args.epochs, seed=427,
                           train=digest(args.data / "train.jsonl"), val=digest(args.data / "val.jsonl"),
                           tokenizer=digest(Path("results/overnight/scratch/tokenizer.json")),
                           microbatch=args.microbatch, checkpoint_from_length=args.checkpoint_from_length)
        record = args.output / f"{args.name}-train.json"
        if args.resume and record.exists():
            existing = json.loads(record.read_text())
            if existing.get("fingerprint") != fingerprint or digest(out / "best.pt") != existing["output_sha256"]:
                raise ValueError("completed output or SFT recipe differs")
            print("already complete", args.name, flush=True)
            return
        mask_check = check_assistant_loss(model, splits["val"]) if args.require_pretrain_step is not None else None
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.00015, weight_decay=0.05, fused=True)
        groups_per_epoch = math.ceil(len(splits["train"]) / 8)
        steps = groups_per_epoch * args.epochs
        resume_path = out / "resume.pt"
        if args.resume and resume_path.exists():
            resume = torch.load(resume_path, map_location="cpu", mmap=True)
            if resume["fingerprint"] != fingerprint:
                raise ValueError("partial SFT recipe differs")
            model.load_state_dict(resume["model"])
            opt.load_state_dict(resume["optimizer"])
            history = resume["history"]
            seen_tokens = history[-1]["target_tokens"]
            elapsed = history[-1]["seconds"]
            del resume
        else:
            history = [dict(epoch=0, val=evaluate(model, splits["val"], args.eval_batch))]
            seen_tokens = 0
            elapsed = 0.
            save(out / "best.pt", dict(model=model.state_dict(), epoch=0, **checkpoint_fields))
        best = min(sum(r["val"].values()) for r in history)
        then = time.perf_counter() - elapsed
        for epoch in range(history[-1]["epoch"]+1, args.epochs+1):
            model.train()
            epoch_sum = torch.zeros((), device="cuda")
            epoch_targets = 0
            for j, group in enumerate(batches(splits["train"], 8, 427 + epoch)):
                t = (epoch-1) * groups_per_epoch + j+1
                rate = min(t / 40, 1.) * (0.25 + 0.75 * (1 + math.cos(math.pi * t / steps)) / 2)
                opt.param_groups[0]["lr"] = rate * 0.00015
                opt.zero_grad(set_to_none=True)
                count = sum(len(ex["ans"]) for ex in group)
                for i in range(0, len(group), args.microbatch):
                    part = group[i : i+args.microbatch]
                    loss = loss_batch(model, part, True)
                    n_target = sum(len(ex["ans"]) for ex in part)
                    share = n_target / count
                    (loss * share).backward()
                    epoch_sum += loss.detach() * n_target
                    epoch_targets += n_target
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                seen_tokens += sum(len(ex["ans"]) for ex in group)
                if t % 100 == 0:
                    print(f"{args.name} step {t}/{steps}", flush=True)
            val = evaluate(model, splits["val"], args.eval_batch)
            history.append(dict(epoch=epoch, val=val, train_nll=float(epoch_sum)/epoch_targets,
                                target_tokens=seen_tokens, seconds=time.perf_counter()-then))
            print(args.name, history[-1], flush=True)
            if sum(val.values()) < best:
                best = sum(val.values())
                save(out / "best.pt", dict(model=model.state_dict(), epoch=epoch, **checkpoint_fields))
            if args.resume and epoch < args.epochs:
                save(resume_path, dict(model=model.state_dict(), optimizer=opt.state_dict(), history=history,
                                       fingerprint=fingerprint))
        info = dict(base=str(args.base), base_sha256=pretrain_sha, base_step=state["step"], params=sum(x.numel() for x in model.parameters()),
                    history=history, fingerprint=fingerprint, assistant_loss_check=mask_check,
                    source_sha256=source_hashes, updated_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                    frozen_pretrained_indexer=frozen_router, output_sha256=digest(out / "best.pt"), train_examples=len(splits["train"]),
                    target_tokens_seen=seen_tokens, optimizer_steps=steps,
                    microbatch=args.microbatch, effective_batch=8, checkpoint_from_length=args.checkpoint_from_length,
                    data_sha256={k:digest(args.data / f"{k}.jsonl") for k in ("train","val","test")},
                    tokenizer_sha256=digest(Path("results/overnight/scratch/tokenizer.json")),
                    gpu=torch.cuda.get_device_name(), peak_mib=torch.cuda.max_memory_allocated() / 2**20)
        tmp = record.with_suffix(".tmp")
        tmp.write_text(json.dumps(info, indent=2)+"\n")
        tmp.replace(record)
        if args.resume and resume_path.exists():
            resume_path.unlink()
    else:
        for version in versions:
            tag = f"{args.name}-{version}"
            result_file = args.output / f"{tag}-test.json"
            recipe_file = out / f"{version}-score-config.json"
            recipe = dict(base_sha256=pretrain_sha,
                          model_sha256=pretrain_sha if version == "base" else digest(out / "best.pt"),
                          test_sha256=digest(args.data / "test.jsonl"), decoder=args.decoder,
                          generation_batch=args.generation_batch, cap=args.decode_cap, oracle=args.oracle_arguments,
                          ifeval_ids_sha256=digest(args.ifeval_ids) if args.ifeval_ids else None,
                          skip_qa=args.skip_qa, source_sha256=source_hashes, readout_version=2)
            matching = args.resume and recipe_file.exists() and json.loads(recipe_file.read_text()) == recipe
            if args.resume and recipe_file.exists() and not matching:
                raise ValueError("saved scoring recipe differs; choose an independent output or rerun without --resume")
            if matching and result_file.exists() and json.loads(result_file.read_text()).get("score_recipe") == recipe:
                print(tag, "already scored", flush=True)
                continue
            if not matching:
                tmp = recipe_file.with_suffix(".partial")
                tmp.write_text(json.dumps(recipe, indent=2))
                tmp.replace(recipe_file)
            if version == "sft":
                adapted = torch.load(out / "best.pt", map_location="cpu", mmap=True)
                if adapted.get("base_sha256", pretrain_sha) != pretrain_sha:
                    raise ValueError("SFT checkpoint lineage differs from input checkpoint")
                model.load_state_dict(adapted["model"])
            from scaling_sft_segments import part_ids
            roles = {x["row"]["id"]:part_ids(x["row"],tokenizer) for x in splits["test"] if x["row"]["source"]=="tools"}
            nll, piece_stats = evaluate_details(model, splits["test"], args.eval_batch, roles)
            (args.output / f"{tag}-tool-parts.json").write_text(json.dumps(
                dict(device="cuda",test_nll=nll["tools"],pieces=piece_stats),indent=2)+"\n")
            output_file = args.output / f"{tag}-generation.jsonl"
            rows = predictions_for_stage(model, tokenizer, splits["test"], output_file, out, recipe, args, matching)
            if args.oracle_arguments:
                forced = []
                for item in splits["test"]:
                    if item["row"]["source"] != "tools":
                        continue
                    gold_name = item["row"]["answer"]["name"]
                    prefix = '{"name":' + json.dumps(gold_name, ensure_ascii=False) + ',"arguments":'
                    forced.append({**item, "pre": item["pre"] + tokenizer.encode(prefix).ids, "forced_text": prefix})
                oracle_file = args.output / f"{tag}-oracle-arguments.jsonl"
                oracle = predictions_for_stage(model, tokenizer, forced, oracle_file, out, recipe, args, matching)
            if not args.skip_qa:
                write_jsonl(args.output / f"{args.name}-{version}-qa.jsonl", qa(model, tokenizer))
            metrics = {source: {k: sum(r[k] for r in group)/len(group) for k in group[0] if k not in ("completion","id","source")}
                       for source in ("tools", "dolly") for group in [[r for r in rows if r["source"]==source]]}
            info = dict(nll=nll, metrics=metrics, examples={s:sum(r["source"] == s for r in rows) for s in metrics},
                        decoder=args.decoder, decode_cap=args.decode_cap, base_sha256=pretrain_sha, score_recipe=recipe, source_sha256=source_hashes)
            if args.oracle_arguments:
                info["oracle_arguments"] = {key: sum(r[key] for r in oracle)/len(oracle)
                                            for key in ("arguments", "schema", "exact", "truncated")}
            if args.decoder == "cache":
                from scratch_sft_cache import cached_decode
                probes = [{"pre": tokenizer.encode(prompt).ids} for prompt in (
                    "Question: What color is a clear daytime sky?\nAnswer:\n",
                    "Question: List two months in order, starting with March.\nAnswer:\n",
                    "Background: " + "The library is open every day. " * 12 + "Question: When does it open?\nAnswer:\n")]
                with torch.inference_mode():
                    ref = reference_decode(model, probes, 8).tolist()
                    fast = cached_decode(model, probes, 8).tolist()
                info["cache_check"] = dict(prefix_lengths=[len(p["pre"]) for p in probes], greedy_reference=ref,
                                           greedy_cached=fast, exact_sequences=sum(a==b for a,b in zip(ref,fast)))
            if state["mode"] == "dsa":
                # Pair complete answers at the actual checkpoint under both backends.
                chosen = []
                for source in ("dolly", "tools"):
                    pool = sorted((x for x in splits["test"] if x["row"]["source"] == source),
                                  key=lambda x: x["row"]["id"])
                    chosen.extend(pool[:8])
                direct_rows = generation(model, tokenizer, chosen, 8, "reference", args.decode_cap)
                cached_rows = generation(model, tokenizer, chosen, 8, "cache", args.decode_cap)
                paired = []
                for direct, fast in zip(direct_rows, cached_rows):
                    if fast["id"] != direct["id"]:
                        raise ValueError("unmatched backend audit")
                    paired.append(dict(id=fast["id"], source=fast["source"], reference=direct, cached=fast,
                                       identical=direct["completion"] == fast["completion"]))
                write_jsonl(args.output / f"{args.name}-{version}-heldout-cache-check.jsonl", paired)
                info["cache_heldout_check"] = dict(examples=len(paired), identical=sum(p["identical"] for p in paired))
                for source, metric in (("tools", "exact"), ("dolly", "word_f1")):
                    selected = [p for p in paired if p["source"] == source]
                    for backend in ("reference", "cached"):
                        info["cache_heldout_check"][f"{source}_{metric}_{backend}"] = sum(
                            p[backend][metric] for p in selected) / len(selected)
            if args.ifeval_ids:
                from scaling_sft_ifeval import evaluate as grade_ifeval
                info["ifeval"], responses = grade_ifeval(model, tokenizer, args.ifeval_ids,
                                                         args.generation_batch, args.decoder)
                write_jsonl(args.output / f"{args.name}-{version}-ifeval.jsonl", responses)
            tmp = result_file.with_suffix(".partial")
            tmp.write_text(json.dumps(info, indent=2)+"\n")
            tmp.replace(result_file)
            print(args.name, version, json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
