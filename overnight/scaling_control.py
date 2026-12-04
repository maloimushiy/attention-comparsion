"""Start the small matched dense continuation from the same donor as DSA."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

from scratch_lm import save


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--destination",type=Path,required=True)
    args=p.parse_args()
    args.destination.mkdir(parents=True,exist_ok=True)
    donor=torch.load(args.source,map_location="cpu",mmap=True)
    if donor["mode"]!="full" or donor["scale"]!="base" or donor["step"]!=3200 or "optimizer" not in donor:
        raise ValueError("Expected complete step 3200 dense 27M training state")
    marker=args.destination/"branch.json"
    with args.source.open("rb") as stream:
        signature=hashlib.file_digest(stream,"sha256").hexdigest()
    if marker.exists():
        if json.loads(marker.read_text())["sha256"]!=signature:
            raise ValueError("Different donor already recorded")
        return
    target=args.destination/"last.pt"
    if not target.exists():
        os.link(args.source,target)
    elif not os.path.samefile(args.source,target):
        raise ValueError("Existing continuation needs inspection")
    marker.write_text(json.dumps(dict(donor=str(args.source),sha256=signature,step=3200),indent=2)+"\n")


if __name__=="__main__":
    main()
