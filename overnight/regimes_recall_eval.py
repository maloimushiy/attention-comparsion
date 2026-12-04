"""Validation-only model selection and paired held-out MQAR evaluation."""

import argparse
import csv
import gzip
import hashlib
import json
import statistics
import time

import numpy as np
import torch

from regimes_recall import (
    ARCHIVED,
    RESULT,
    RUN,
    SEEDS,
    VAL,
    TEST,
    folder_for,
    model_for,
    split_data,
    train,
    stream,
)


def dump(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def save_csv(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def data_for(split):
    return [split_data(split, *spec) for spec in (VAL if split == "val" else TEST)]


def audit():
    evaluation = set()
    manifests = []
    for split in ("val", "test"):
        for (x, _, _), entry in data_for(split):
            manifests.append(entry)
            for row in x:
                d = hashlib.sha256(row.tobytes()).digest()
                if d in evaluation:
                    raise ValueError("Duplicate validation/test input.")
                evaluation.add(d)
    streams = {}
    for seed in SEEDS:
        tasks = {k: stream(k, 100000 + seed + k) for k in (8, 32, 128)}
        h = hashlib.sha256()
        for i in range(1200):
            k = (8, 32, 128)[i % 3]
            for item in tasks[k].sample_train(16):
                raw = np.asarray(item.prompt, dtype="<u2").tobytes()
                if hashlib.sha256(raw).digest() in evaluation:
                    raise ValueError("Training/heldout overlap.")
                h.update(raw)
        streams[seed] = h.hexdigest()
    dump(
        RESULT / "data.json",
        dict(
            training_examples_per_seed=19200,
            training_order_sha256=streams,
            heldout=manifests,
            unique_heldout_sequences=len(evaluation),
            training_overlap=0,
        ),
    )


@torch.inference_mode()
def score(mode, seed, shards, intervene):
    model = model_for(mode, seed)
    folder = folder_for(mode, seed)
    path = folder / "final.pt"
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    model.eval()
    rows = []
    for arrays, info in shards:
        length, keys = info["length"], info["keys"]
        x, p, target = [
            torch.as_tensor(z.astype(np.int64), device="cuda") for z in arrays
        ]
        bs = 16 if length == 512 else 8 if length == 1024 else 4
        for start in range(0, len(x), bs):
            xb, pos, y = (
                x[start : start + bs],
                p[start : start + bs],
                target[start : start + bs],
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(xb, pos)[0].argmax(-1)
            correct = pred == y
            stats = [correct.sum(1), correct.all(1)]
            if intervene:
                pairs = xb[:, : 2 * keys : 2]
                key_index = (
                    (pairs[:, None, :] == xb.gather(1, pos)[:, :, None])
                    .long()
                    .argmax(-1)
                )
                other = xb.clone()
                other[:, 1 : 2 * keys : 2] = xb[:, 1 : 2 * keys : 2].flip([1])
                y2 = other[:, 1 : 2 * keys : 2].gather(1, key_index)
                assert (
                    torch.equal(xb[:, 1 : 2 * keys : 2].gather(1, key_index), y)
                    and (y != y2).all()
                )
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    swap = model(other, pos)[0].argmax(-1)
                stats.extend(
                    [
                        (swap == y2).sum(1),
                        (correct & (swap == y2)).sum(1),
                        (swap == y).sum(1),
                    ]
                )
            result = torch.stack([r.long() for r in stats], dim=-1).cpu().tolist()
            for j, values in enumerate(result):
                row = dict(
                    mode=mode,
                    seed=seed,
                    length=length,
                    keys=keys,
                    example=start + j,
                    correct=values[0],
                    exact=values[1],
                )
                if intervene:
                    row.update(
                        swap_correct=values[2], both_correct=values[3], stale=values[4]
                    )
                rows.append(row)
    meta = json.loads((folder / "meta.json").read_text())
    model_meta = dict(
        mode=mode,
        seed=seed,
        path=str(path),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        parameters=sum(v.numel() for v in model.parameters()),
        train_seconds=meta["train_seconds"],
        train_peak_mib=meta["train_peak_alloc_mib"],
        archived=mode in ARCHIVED,
    )
    return rows, model_meta


def select():
    shards = data_for("val")
    leaderboard = []
    for mode in ("sharp", "hot8", "product"):
        rows, _ = score(mode, 73, shards, False)
        scores = {}
        for _, info in shards:
            g = [
                r
                for r in rows
                if r["length"] == info["length"] and r["keys"] == info["keys"]
            ]
            scores[str(info["keys"])] = sum(r["correct"] for r in g) / (
                len(g) * info["keys"]
            )
        leaderboard.append(
            dict(
                mode=mode,
                accuracy_by_keys=scores,
                mean=statistics.mean(scores.values()),
            )
        )
    selected = max(leaderboard, key=lambda r: r["mean"])["mode"]
    config = dict(
        seed=73,
        criterion="mean query accuracy at K128/T512 and K256/T1024",
        candidates=leaderboard,
        winner=selected,
    )
    previous = RESULT / "selection.json"
    if previous.exists() and json.loads(previous.read_text()) != config:
        raise ValueError("Frozen selection differs.")
    dump(previous, config)
    print(json.dumps(config), flush=True)


def replicate():
    winner = json.loads((RESULT / "selection.json").read_text())["winner"]
    for seed in SEEDS[1:]:
        train(winner, seed)


def export_training(winner):
    checkpoints, history = [], []
    trained = [("full", s) for s in SEEDS] + [
        (mode, 73) for mode in ("hot8", "product")
    ]
    if winner not in ARCHIVED:
        trained += [(winner, s) for s in SEEDS[1:]]
    for mode, seed in sorted(trained):
        folder = RUN / f"{mode}-s{seed}"
        meta = json.loads((folder / "meta.json").read_text())
        checkpoint = folder / "final.pt"
        checkpoints.append(
            dict(
                **meta,
                path=str(checkpoint),
                sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            )
        )
        with (folder / "train.csv").open() as f:
            history.extend(
                dict(model=mode, seed=seed, **row) for row in csv.DictReader(f)
            )
    dump(RESULT / "new-checkpoints.json", checkpoints)
    save_csv(RESULT / "training.csv", history)


def test():
    winner = json.loads((RESULT / "selection.json").read_text())["winner"]
    modes = list(dict.fromkeys(["full", "dsa", "linear", "sharp", winner]))
    # No test readout until the selection and every independent replication checkpoint exist.
    for mode in modes:
        for seed in SEEDS:
            if not (folder_for(mode, seed) / "final.pt").exists():
                raise FileNotFoundError(folder_for(mode, seed))
    t0 = time.monotonic()
    shards = data_for("test")
    allrows, models = [], []
    for seed in SEEDS:
        for mode in modes:
            rows, meta = score(mode, seed, shards, True)
            allrows.extend(rows)
            models.append(meta)
            print("scored", seed, mode, flush=True)
    with gzip.open(RESULT / "sequences.csv.gz", "wt") as f:
        w = csv.DictWriter(f, fieldnames=allrows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(allrows)
    save_csv(RESULT / "models.csv", models)
    export_training(winner)
    dump(
        RESULT / "runtime.json",
        dict(
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            evaluation_seconds=time.monotonic() - t0,
            new_training_seconds=sum(
                m["train_seconds"] for m in models if not m["archived"]
            ),
            extra_candidate_seconds={
                m: json.loads((folder_for(m, 73) / "meta.json").read_text())[
                    "train_seconds"
                ]
                for m in ("hot8", "product")
                if m != winner
            },
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("audit", "select", "replicate", "test"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    RESULT.mkdir(exist_ok=True, parents=True)
    {"audit": audit, "select": select, "replicate": replicate, "test": test}[
        args.action
    ]()


if __name__ == "__main__":
    main()
