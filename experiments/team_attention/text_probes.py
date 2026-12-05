"""Run the historical character-level probes against a trained teammate checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from attention_lab.mla import build_model
from attention_lab.model import Config, Model
from text_context_report import replace_prefix
from text_lm import corpus, evaluate
from text_tasks import generate, rank


class TextProbeModel(nn.Module):
    def __init__(self, backbone, context):
        super().__init__()
        self.backbone = backbone
        # The historical probes read these two attributes for crop length and device.
        self.position = SimpleNamespace(num_embeddings=context)

    @property
    def token(self):
        return self.backbone.embed

    def forward(self, tokens):
        return self.backbone(tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    alphabet, (training, _, test) = corpus()
    if "config" in saved:
        config = Config(**saved["config"])
        base = build_model(config, saved["rank"], saved["rope_dim"] or 16) if "rank" in saved else Model(config)
    else:
        from shakespeare import build

        arch, seed = args.checkpoint.stem.rsplit("-", 1)
        base = build(arch, len(alphabet), int(seed))
    base.load_state_dict(saved["model"])
    base.cuda().eval()
    counts = torch.bincount(training[:-1]*len(alphabet)+training[1:], minlength=len(alphabet)**2)
    counts = counts.reshape(len(alphabet), -1).double()+.1
    logp = (counts/counts.sum(-1, keepdim=True)).log().cuda()
    items_path = Path("results/long-context/line-questions.json")
    items = json.loads(items_path.read_text())
    gpu = test.cuda()
    model = TextProbeModel(base, 2048).eval()
    language = [evaluate(model, gpu, t, anchor=2048) for t in (256, 512, 1024, 2048)]
    probes = []
    for context in (1024, 2048):
        model.position.num_embeddings = context
        targets, pred, bigram = rank(model, logp, alphabet, test, items)
        probes.append(dict(context=context, correct=sum(a==b for a,b in zip(targets,pred)),
                           total=len(pred), bigram=sum(a==b for a,b in zip(targets,bigram)),
                           predictions=pred, **replace_prefix(model, gpu, context)))
    result = dict(checkpoint=args.checkpoint.name, sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  questions_sha256=hashlib.sha256(items_path.read_bytes()).hexdigest(), language=language, probes=probes,
                  prompt="KING RICHARD III:\n", generation=generate(model, alphabet, "KING RICHARD III:\n", chars=256, temperature=.85, seed=8873))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.with_suffix(".tmp").write_text(json.dumps(result, indent=2)+"\n")
    args.output.with_suffix(".tmp").replace(args.output)


if __name__ == "__main__":
    main()
