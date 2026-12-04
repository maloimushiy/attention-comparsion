"""Frozen, paired evaluation of the four scaling checkpoints up to 10,240 BPE tokens."""

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np


RESULT = Path("results/overnight/scaling-heldout")
ROOTS = {
    "fineweb": Path("runs/scaling-data/fineweb"),
    "pg19": Path("runs/overnight-scratch/pg19"),
}
CONTEXTS = (128, 512, 1024, 2048, 4096, 8192, 10240)
ANCHOR, TARGETS = max(CONTEXTS), 128


def split_hashes():
    return {
        k: hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
        for k, root in ROOTS.items()
    }


def load_data():
    return {
        k: np.memmap(root / "test.bin", mode="r", dtype="<u2")
        for k, root in ROOTS.items()
    }


def make_protocol():
    data = load_data()
    case_lists = {}
    for domain, root in ROOTS.items():
        ids = data[domain]
        offsets = np.load(root / "test.offsets.npy")
        assert offsets[-1] == len(ids)
        if domain == "fineweb":
            ends = np.linspace(ANCHOR, len(ids) - 1, 64, dtype=np.int64)
            assert np.min(np.diff(ends)) > ANCHOR
            case_lists["fineweb_packed"] = [
                dict(
                    group=i,
                    doc=int(np.searchsorted(offsets, end, side="right") - 1),
                    end=int(end),
                )
                for i, end in enumerate(ends)
            ]
        per_doc = 4 if domain == "pg19" else 2
        cases = []
        for i, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:])):
            elig = stop - start - ANCHOR
            if elig < 1:
                continue
            count = min(per_doc, 1 + (elig - 1) // TARGETS)
            # Fixed within-document windows with distinct, nonoverlapping target positions.
            points = np.linspace(start + ANCHOR, stop - 1, num=count, dtype=np.int64)
            if count > 1:
                assert np.min(np.diff(points)) >= TARGETS
            cases.extend(dict(group=i, doc=i, end=int(end)) for end in points)
        case_lists[domain + "_long_docs"] = cases
    for name, cases in case_lists.items():
        domain = name.split("_")[0]
        ids = data[domain]
        for j, c in enumerate(cases):
            donor = (j + len(cases) // 2) % len(cases)
            while cases[donor]["doc"] == c["doc"]:
                donor = (donor + 1) % len(cases)
            c["donor_end"] = cases[donor]["end"]
            end = c["end"]
            c["target_sha256"] = hashlib.sha256(
                ids[end - TARGETS + 1 : end + 1].tobytes()
            ).hexdigest()
    return dict(
        version=1,
        context_tokens=CONTEXTS,
        target_tokens_per_case=TARGETS,
        manifest_sha256=split_hashes(),
        cases=case_lists,
    )


def prepare():
    RESULT.mkdir(parents=True, exist_ok=True)
    path = RESULT / "protocol.json"
    text = json.dumps(make_protocol(), indent=2) + "\n"
    if path.exists() and path.read_text() != text:
        raise ValueError("Frozen protocol differs from input data")
    path.write_text(text)


def ci(values, group_ids):
    # Resample entire books or web documents to keep repeated positions from one source together.
    ids = np.asarray(group_ids)
    groups = np.unique(ids)
    if len(groups) < 2:
        raise ValueError("need multiple resampling groups")
    vals = np.asarray(values)
    sums = np.array([vals[ids == g].sum() for g in groups])
    counts = np.array([int((ids == g).sum()) for g in groups])
    rng = np.random.default_rng(9987)
    draws = rng.integers(len(groups), size=(2000, len(groups)))
    means = sums[draws].sum(1) / counts[draws].sum(1)
    return dict(
        mean=float(vals.mean()),
        lo=float(np.quantile(means, 0.025)),
        hi=float(np.quantile(means, 0.975)),
        resampling_groups=len(groups),
    )


def evaluate(checkpoint, device):
    # Reporting and frozen-protocol preparation need only NumPy on a CPU machine.
    import torch
    import torch.nn.functional as F
    from scratch_lm import load_gpt

    device = torch.device(device)
    with torch.inference_mode():
        path = RESULT / "protocol.json"
        protocol = json.loads(path.read_text())
        if protocol["manifest_sha256"] != split_hashes():
            raise ValueError("Corpus manifests differ from frozen test suite.")
        cfg = json.loads((checkpoint.parent / "config.json").read_text())
        if cfg["sources"] != protocol["manifest_sha256"]:
            raise ValueError("Checkpoint trained against different manifests")
        state = torch.load(checkpoint, map_location="cpu", mmap=True)
        model = load_gpt(state, device)
        data = load_data()
        summary, allrows = {}, []
        t0 = time.monotonic()
        for name, cases in protocol["cases"].items():
            ids = data[name.split("_")[0]]
            scores = {}
            nlls = {}
            groups = [c["group"] for c in cases]
            for label in [str(k) for k in CONTEXTS] + ["10240_replace"]:
                length = ANCHOR if label.endswith("replace") else int(label)
                rows = []
                for j, c in enumerate(cases):
                    end = c["end"]
                    original = np.array(ids[end - length : end], dtype=np.int64)
                    target_ids = ids[end - TARGETS + 1 : end + 1]
                    if (
                        hashlib.sha256(target_ids.tobytes()).hexdigest()
                        != c["target_sha256"]
                    ):
                        raise ValueError("Target tokens differ from frozen protocol")
                    if label.endswith("replace"):
                        donor = c["donor_end"]
                        original[:-1024] = ids[donor - length : donor - 1024]
                    x = torch.tensor(original, device=device).unsqueeze(0)
                    y = torch.tensor(
                        np.asarray(target_ids, dtype=np.int64), device=device
                    )
                    with torch.autocast(device.type, dtype=torch.bfloat16):
                        pred = model(x, last=TARGETS).float()[0]
                    row = dict(
                        suite=name,
                        context=label,
                        case=j,
                        group=c["group"],
                        end=end,
                        nll=F.cross_entropy(pred, y).item(),
                        correct=int((pred.argmax(-1) == y).sum()),
                    )
                    rows.append(row)
                allrows.extend(rows)
                nlls[label] = np.array([r["nll"] for r in rows])
                nll = float(nlls[label].mean())
                scores[label] = dict(
                    nll=nll,
                    ppl=math.exp(nll),
                    targets=len(rows) * TARGETS,
                    accuracy=sum(r["correct"] for r in rows) / (len(rows) * TARGETS),
                )
            summary[name] = dict(
                scores=scores,
                long_minus_short_nll=ci(nlls["10240"] - nlls["1024"], groups),
                replaced_minus_original_nll=ci(
                    nlls["10240_replace"] - nlls["10240"], groups
                ),
            )
            print(name, scores["1024"], scores["10240"], flush=True)
        folder = RESULT / checkpoint.parent.name
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / (checkpoint.stem + "-windows.csv")).open("w") as out:
            writer = csv.DictWriter(out, fieldnames=allrows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(allrows)
        with checkpoint.open("rb") as stream:
            ckhash = hashlib.file_digest(stream, "sha256").hexdigest()
        result = dict(
            run=checkpoint.parent.name,
            checkpoint=str(checkpoint),
            checkpoint_sha256=ckhash,
            protocol_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            step=state["step"],
            parameters=state["params"],
            predictions=state["predictions"],
            suites=summary,
            seconds=time.monotonic() - t0,
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
        )
        (folder / (checkpoint.stem + ".json")).write_text(
            json.dumps(result, indent=2) + "\n"
        )


def main():
    parser = argparse.ArgumentParser()
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--prepare", action="store_true")
    target.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        evaluate(args.checkpoint, "cuda")


if __name__ == "__main__":
    main()
