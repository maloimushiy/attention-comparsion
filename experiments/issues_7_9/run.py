"""Runners for issues #7–#9. Each writes CSV, JSON and PNG files into its output folder."""
from pathlib import Path

import numpy as np
import torch

import checks
import diff_attention as da
import strided_mask as sm
from common import (SEEDS, device, half_dtype, metadata, parameters, sha256, timed, train, write_csv,
                    write_json)


def plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as pyplot
    return pyplot


# ---------------------------------------------------------------- issue 7

def run_differential(out, seeds=SEEDS, steps=1200, batch=16, dev=None, log=print):
    out, dev = Path(out), dev or device()
    write_json(out / "checks.json", dict(attention=checks.check_diff_attention(), data=checks.check_diff_data()))
    test = da.base_examples(da.TEST_SIZE, da.TEST_SEED)
    rows, runs = [], []
    for seed in seeds:
        x, pos, y = da.train_set(seed, steps * batch)
        for arch in ("softmax", "diff"):
            log(f"[issue 7] {arch}, seed {seed}")
            model = da.build(arch, seed).to(dev)
            info = train(model, lambda i: (x[batch * i:batch * (i + 1)].astype(np.int64),
                                           pos[batch * i:batch * (i + 1)], y[batch * i:batch * (i + 1)]),
                         steps, dev, log)
            rows += [dict(arch=arch, seed=seed, **r) for r in da.evaluate(model, dev, test)]
            runs.append(dict(arch=arch, seed=seed, parameters=parameters(model), batch=batch,
                             train_tokens=steps * batch * da.LENGTH, supervised_queries=steps * batch * da.KEYS,
                             train_stream_sha256=sha256(x, pos, y),
                             lambda_final=[float(b.attention.lam()) for b in model.blocks] if arch == "diff" else None,
                             **info))
            torch.save(model.state_dict(), out / f"{arch}-s{seed}.pt")
            write_csv(out / "by-seed.csv", rows)
    write_json(out / "runs.json", dict(meta=metadata(), length=da.LENGTH, keys=da.KEYS, levels=da.LEVELS,
                                       test_seed=da.TEST_SEED, test_sequences=da.TEST_SIZE, runs=runs))
    summary = level_summary(rows, da.LEVELS)
    write_csv(out / "summary.csv", summary)
    plot_levels(summary, da.LEVELS, out / "accuracy.png", f"Length {da.LENGTH}, levels seen in training")
    return summary


def run_differential_stress(out, seeds=SEEDS, dev=None):
    """The trained #7 checkpoints on up to 24 similar distractors per key; training saw at most 8."""
    out, dev = Path(out), dev or device()
    write_json(out / "stress-checks.json", checks.check_diff_data(16, da.STRESS_DMAX, da.STRESS_LEVELS))
    base = da.base_examples(da.TEST_SIZE, da.STRESS_SEED, da.STRESS_DMAX)
    length = da.geometry(da.STRESS_DMAX)[1]
    rows = []
    for seed in seeds:
        for arch in ("softmax", "diff"):
            model = da.build(arch, seed).to(dev)
            model.load_state_dict(torch.load(out / f"{arch}-s{seed}.pt", map_location=dev))
            model.eval()
            rows += [dict(arch=arch, seed=seed, length=length, **r)
                     for r in da.evaluate(model, dev, base, levels=da.STRESS_LEVELS)]
    write_csv(out / "stress-by-seed.csv", rows)
    summary = level_summary(rows, da.STRESS_LEVELS)
    write_csv(out / "stress-summary.csv", summary)
    plot_levels(summary, da.STRESS_LEVELS, out / "stress.png", f"Length {length}, up to 3× the training level")
    return summary


def level_summary(rows, levels):
    summary = []
    for arch in ("softmax", "diff"):
        for level in levels:
            group = [r for r in rows if r["arch"] == arch and r["level"] == level]
            total = {k: sum(r[k] for r in group) for k in ("queries", "correct", "similar", "other_key", "other", "exact")}
            acc = [r["accuracy_pct"] for r in group]
            summary.append(dict(arch=arch, level=level, seeds=len(group), accuracy_mean_pct=float(np.mean(acc)),
                                accuracy_min_pct=min(acc), accuracy_max_pct=max(acc), **total))
    return summary


def plot_levels(summary, levels, path, title):
    pyplot = plt()
    fig, axes = pyplot.subplots(1, 2, figsize=(11, 4))
    for arch, label in (("softmax", "Softmax 4×32"), ("diff", "Differential 2×(2×32)")):
        s = [r for r in summary if r["arch"] == arch]
        axes[0].errorbar(levels, [r["accuracy_mean_pct"] for r in s],
                         yerr=[[r["accuracy_mean_pct"] - r["accuracy_min_pct"] for r in s],
                               [r["accuracy_max_pct"] - r["accuracy_mean_pct"] for r in s]],
                         marker="o", capsize=3, label=label)
        axes[1].plot(levels, [100 * r["similar"] / r["queries"] for r in s], marker="o", label=label)
    axes[0].set(xlabel="Similar distractors per key", ylabel="Accuracy, % (mean, min–max over seeds)",
                xticks=levels)
    axes[1].set(xlabel="Similar distractors per key", ylabel="Answered with a similar key's value, %",
                xticks=levels)
    for ax in axes:
        ax.grid(alpha=.3)
        ax.legend()
        ax.ticklabel_format(axis="y", useOffset=False, style="plain")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


# ---------------------------------------------------------------- issue 8

DISTANCE_BINS = (1, 16, 32, 47, 64, 128, 256, 512)
PREFILL = ((512, 16), (2048, 4), (8192, 1), (32768, 1))


def run_strided(out, seeds=SEEDS, steps=1200, dev=None, log=print, prefill=PREFILL):
    out, dev = Path(out), dev or device()
    write_json(out / "checks.json", dict(fp64_cpu=checks.check_strided_mask(), flex=checks.check_flex(dev)))
    counts, runs = [], []
    for seed in seeds:
        for name, (window, stride) in sm.PATTERNS.items():
            log(f"[issue 8] {name}, seed {seed}")
            model = sm.build(name, seed).to(dev)
            info = train(model, sm.train_batches(seed), steps, dev, log)
            for row in sm.predictions(model, dev):
                d, ok = row["distance"].ravel(), row["correct"].ravel()
                total = np.bincount(d, minlength=sm.LENGTH)
                right = np.bincount(d, weights=ok, minlength=sm.LENGTH)
                for dist in np.nonzero(total)[0]:
                    counts.append(dict(pattern=name, seed=seed, keys=row["keys"], distance=int(dist),
                                       readable=bool(sm.readable(np.array([dist]), window, stride)[0]),
                                       queries=int(total[dist]), correct=int(right[dist])))
            runs.append(dict(pattern=name, seed=seed, window=window, stride=stride, parameters=parameters(model),
                             **info))
            torch.save(model.state_dict(), out / f"{name}-s{seed}.pt")
            write_csv(out / "by-distance.csv", counts)
    write_json(out / "runs.json", dict(meta=metadata(), budget=sm.BUDGET, patterns=sm.PATTERNS, runs=runs))
    write_csv(out / "accessible.csv", accessible_rows())
    summary = summarize_strided(counts)
    write_csv(out / "summary.csv", summary)
    plot_strided(out, counts)
    write_csv(out / "prefill.csv", prefill_timings(dev, out, seeds[0], prefill, log))
    return summary


def accessible_rows():
    data = sm.mqar_v1()
    rows = []
    for name, (window, stride) in sm.PATTERNS.items():
        all_positions = [sm.accessible(t, window, stride) for t in range(sm.LENGTH)]
        query_positions = np.concatenate([data["test", sm.LENGTH, k][1].ravel() for k in sm.LOADS])
        at_queries = [sm.accessible(int(t), window, stride) for t in query_positions]
        off = None if window is None else sm.offsets(window, stride)
        odd_far = None if window is None else int(((off >= window) & (off % 2 == 1)).sum())
        rows.append(dict(pattern=name, window=window, stride=stride,
                         max_keys=max(all_positions), mean_keys_all_positions=float(np.mean(all_positions)),
                         mean_keys_test_queries=float(np.mean(at_queries)),
                         odd_far_offsets=odd_far,
                         farthest=None if window is None else int(off.max())))
    return rows


def summarize_strided(counts):
    rows = []
    for name in sm.PATTERNS:
        for lo, hi in zip(DISTANCE_BINS, DISTANCE_BINS[1:]):
            for readable in (True, False):
                group = [c for c in counts if c["pattern"] == name and lo <= c["distance"] < hi
                         and c["readable"] == readable]
                if not group:
                    continue
                seeds = sorted({c["seed"] for c in group})
                acc = [100 * sum(c["correct"] for c in group if c["seed"] == s)
                       / sum(c["queries"] for c in group if c["seed"] == s) for s in seeds]
                rows.append(dict(pattern=name, distance_from=lo, distance_to=hi - 1, readable=readable,
                                 seeds=len(seeds), queries_per_seed=sum(c["queries"] for c in group) // len(seeds),
                                 accuracy_mean_pct=float(np.mean(acc)), accuracy_min_pct=min(acc),
                                 accuracy_max_pct=max(acc)))
    return rows


def plot_strided(out, counts):
    pyplot = plt()
    fig, axes = pyplot.subplots(1, 2, figsize=(12, 4.2))
    centers = [f"{lo}–{hi - 1}" for lo, hi in zip(DISTANCE_BINS, DISTANCE_BINS[1:])]
    for name in sm.PATTERNS:
        acc = []
        for lo, hi in zip(DISTANCE_BINS, DISTANCE_BINS[1:]):
            group = [c for c in counts if c["pattern"] == name and lo <= c["distance"] < hi]
            acc.append(100 * sum(c["correct"] for c in group) / max(1, sum(c["queries"] for c in group)))
        axes[0].plot(centers, acc, marker="o", label=name)
        stride = sm.PATTERNS[name][1]
        if stride is None:
            continue
        # Beyond every window: accuracy by the offset from the pattern's own stride.
        far = [c for c in counts if c["pattern"] == name and c["distance"] >= sm.BUDGET]
        mod = np.arange(stride)
        q = np.array([sum(c["queries"] for c in far if c["distance"] % stride == m) for m in mod])
        r = np.array([sum(c["correct"] for c in far if c["distance"] % stride == m) for m in mod])
        # Offsets without any query (e.g. even ones, see the module docstring) stay empty.
        acc = np.where(q > 0, 100 * r / np.maximum(q, 1), np.nan)
        axes[1].plot(mod, acc, marker=".", label=f"{name} (stride {stride})")
    axes[0].set(xlabel="Distance from value to query, tokens", ylabel="Accuracy, % (all seeds)")
    axes[1].set(xlabel="Distance mod stride (distance ≥ 47)", ylabel="Accuracy, % (all seeds)")
    for ax in axes:
        ax.grid(alpha=.3)
        ax.legend()
    axes[0].tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out / "accuracy.png", dpi=150)


def prefill_timings(dev, out, seed, lengths=PREFILL, log=print):
    """Attention operator alone (heads 4 × 32) and the trained model forward at T=512, batch 16."""
    dtype = half_dtype(dev)
    rows = []
    flex = None
    try:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
        flex = torch.compile(flex_attention)
    except Exception as e:  # noqa: BLE001
        log(f"FlexAttention unavailable: {e}")
    for t, b in lengths:
        q, k, v = (torch.randn(b, 4, t, 32, device=dev, dtype=dtype) for _ in range(3))
        cases = [("full", "sdpa_causal", lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True))]
        for name, (window, stride) in sm.PATTERNS.items():
            if window is None:
                continue
            if t <= 8192:
                m = sm.mask(t, window, stride, dev)
                cases.append((name, "sdpa_bool_mask",
                              lambda m=m: torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=m)))
            idx = sm.gather_index(t, window, stride, dev)
            cases.append((name, "gather", lambda idx=idx: sm.gather_attention(q, k, v, *idx)))
            if flex is not None:
                try:
                    block = create_block_mask(sm.flex_mask(window, stride), None, None, t, t, device=dev)
                    flex(q, k, v, block_mask=block)
                    cases.append((name, "flex", lambda block=block: flex(q, k, v, block_mask=block)))
                except Exception as e:  # noqa: BLE001
                    log(f"flex {name} T={t}: {type(e).__name__}")
        for name, impl, fn in cases:
            try:
                with torch.inference_mode():
                    stats = timed(fn, dev, reps=30, warmup=5)
                rows.append(dict(scope="attention", pattern=name, implementation=impl, length=t, batch=b,
                                 dtype=str(dtype), **stats))
            except torch.OutOfMemoryError:
                rows.append(dict(scope="attention", pattern=name, implementation=impl, length=t, batch=b,
                                 dtype=str(dtype), status="oom"))
                torch.cuda.empty_cache()
        del q, k, v
    data = sm.mqar_v1()
    x, pos, _ = (torch.as_tensor(a[:16], device=dev) for a in data["test", sm.LENGTH, 32])
    for name in sm.PATTERNS:
        model = sm.build(name, seed).to(dev).eval()
        model.load_state_dict(torch.load(Path(out) / f"{name}-s{seed}.pt", map_location=dev))
        for impl in ("sdpa", "gather") if sm.PATTERNS[name][0] is not None else ("sdpa",):
            for block in model.blocks:
                block.attention.backend = impl
            with torch.inference_mode(), torch.autocast(dev.type, dtype=dtype, enabled=dev.type == "cuda"):
                stats = timed(lambda: model(x, pos), dev, reps=30, warmup=5)
            rows.append(dict(scope="model_forward", pattern=name, implementation=impl, length=sm.LENGTH, batch=16,
                             dtype=str(dtype), **stats))
    return rows


# ---------------------------------------------------------------- issue 9

def run_streaming(out, model_name=None, books=20, tokens=8192, cache=256, sinks=4, dev=None, log=print,
                  contexts=(1024, 2048, 4096, 8192)):
    import streaming as st
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out, dev = Path(out), dev or device()
    model_name = model_name or st.MODEL
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    log("[issue 9] downloading PG-19 test books")
    corpus = st.pg19_books(tokenizer, books, tokens, log)
    write_json(out / "books.json", [{k: v for k, v in b.items() if k != "ids"} for b in corpus])

    # Exactness checks in FP32: our forward vs Hugging Face, ring cache vs explicit mask.
    hf = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).to(dev).eval()
    neox = st.NeoX(hf, cache, sinks)
    ids = torch.as_tensor(corpus[0]["ids"][:1024], device=dev)[None]
    with torch.inference_mode():
        ref = hf(ids).logits.float()
        ours = neox.head(neox.hidden(ids, "full")).float()
    check = dict(hf_logits_max_abs=float((ref - ours).abs().max()),
                 hf_argmax_agreement=float((ref.argmax(-1) == ours.argmax(-1)).float().mean()), sequential={})
    steps = cache + 160
    ids = torch.as_tensor(corpus[0]["ids"][:steps], device=dev)[None]
    for policy in st.POLICIES:
        with torch.inference_mode():
            parallel = neox.head(neox.hidden(ids, policy)).float()[0]
            c = neox.new_cache(policy, steps, torch.float32)
            seq = torch.stack([neox.step(ids[0, t], c)[0].float() for t in range(steps)])
        check["sequential"][policy] = dict(steps=steps, logits_max_abs=float((seq - parallel).abs().max()),
                                           after_eviction_max_abs=float((seq[cache:] - parallel[cache:]).abs().max()))
    write_json(out / "checks.json", check)
    log(f"checks: {check}")
    del hf, neox
    torch.cuda.empty_cache()

    hf = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16).to(dev).eval()
    neox = st.NeoX(hf, cache, sinks)
    bins = st.depth_bins(tokens, cache)
    rows = []
    for book in corpus:
        ids = torch.as_tensor(book["ids"], device=dev)[None]
        for policy in st.POLICIES:
            nll = neox.nll(ids, policy).double().cpu().numpy()
            for lo, hi in bins:
                part = nll[lo:hi]
                rows.append(dict(book=book["name"], policy=policy, depth_from=lo, depth_to=hi,
                                 tokens=len(part), nll_sum=float(part.sum()), nll_mean=float(part.mean())))
        log(f"  {book['name']}: " + ", ".join(
            f"{p}={np.mean([r['nll_mean'] for r in rows if r['book'] == book['name'] and r['policy'] == p]):.3f}"
            for p in st.POLICIES))
        write_csv(out / "nll-by-book.csv", rows)
    summary = []
    for policy in st.POLICIES:
        for lo, hi in bins:
            group = [r for r in rows if r["policy"] == policy and r["depth_from"] == lo]
            full = {r["book"]: r["nll_mean"] for r in rows if r["policy"] == "full" and r["depth_from"] == lo}
            diff = np.array([r["nll_mean"] - full[r["book"]] for r in group])
            boot = np.random.default_rng(0).choice(diff, (2000, len(diff))).mean(1)
            nll = sum(r["nll_sum"] for r in group) / sum(r["tokens"] for r in group)
            summary.append(dict(policy=policy, depth_from=lo, depth_to=hi, books=len(group),
                                tokens=sum(r["tokens"] for r in group), nll=nll, ppl=float(np.exp(nll)),
                                minus_full_mean=float(diff.mean()), minus_full_ci_lo=float(np.percentile(boot, 2.5)),
                                minus_full_ci_hi=float(np.percentile(boot, 97.5))))
    write_csv(out / "summary.csv", summary)
    write_csv(out / "decode.csv", decode_timings(neox, dev, contexts, log))
    write_json(out / "runs.json", dict(meta=metadata(), model=model_name, cache=cache, sinks=sinks, books=len(corpus),
                                       tokens_per_book=tokens, scored_tokens_per_policy=sum(
                                           r["tokens"] for r in rows if r["policy"] == "full"),
                                       first_scored_step=cache, dtype="float16"))
    plot_streaming(summary, out / "nll.png", f"{model_name}, cache {cache}, {len(corpus)} PG-19 books")
    return summary


def plot_streaming(summary, path, title):
    pyplot = plt()
    fig, ax = pyplot.subplots(figsize=(7, 4))
    for policy in dict.fromkeys(r["policy"] for r in summary):
        s = [r for r in summary if r["policy"] == policy]
        ax.plot([f"{r['depth_from']}–{r['depth_to']}" for r in s], [float(r["nll"]) for r in s], marker="o",
                label=policy)
    ax.set(xlabel="Position of the predicting step in the book", ylabel="NLL, nats/token", title=title)
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def decode_timings(neox, dev, contexts, log=print):
    """One decode step at batch 1 (embedding, all layers, logits) with a ring already filled to `t`."""
    import streaming as st
    rows = []
    for policy in st.POLICIES:
        for t in contexts if policy == "full" else contexts[-1:]:
            c = neox.new_cache(policy, t + 64, torch.float16)
            for j in range(t):
                c["token"][neox.slot(policy, j)] = j
            c["k"].normal_()
            c["v"].normal_()
            c["t"] = t
            token = torch.tensor(1, device=dev)
            stats = timed(lambda: neox.step(token, c), dev, reps=40, warmup=10)
            rows.append(dict(policy=policy, context=t, cache_tokens=min(t, c["k"].size(3)),
                             cache_bytes=st.NeoX.cache_bytes(c) if policy != "full" else
                             2 * c["k"][:, :, :, :t].nbytes, **stats))
            log(f"  decode {policy} @ {t}: {stats['median_ms']:.2f} ms")
            del c
    return rows
