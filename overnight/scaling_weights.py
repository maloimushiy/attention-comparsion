"""Write a checksum index of the final six language models and their SFT weights."""
import csv
import hashlib
import json
from pathlib import Path


def main():
    rows=[]
    for scale in ("base","300m"):
        for mode in ("full","hybrid","dsa"):
            pre=Path(f"runs/overnight-scaling/{mode}-{scale}-s723")
            cfg=json.loads((pre/"config.json").read_text())
            for stage,weights in (("pretrain",pre/"step-006400.pt"),
                                  ("sft",Path(f"runs/overnight/scaling-sft/{mode}-{scale}/best.pt"))):
                with weights.open("rb") as src:
                    digest=hashlib.file_digest(src,"sha256").hexdigest()
                qa=json.loads(Path(f'results/scaling/benchmarks/{mode}-{scale}'+
                                  ('-sft' if stage=='sft' else '')+'-run.json').read_text())
                if qa["sha256"] != digest:
                    raise ValueError(f"{weights}: different checksum from scored checkpoint")
                rows.append(dict(mode=mode,scale=scale,params=cfg["params"],stage=stage,
                                 path="~/efficient-attention/"+str(weights),bytes=weights.stat().st_size,sha256=digest))
    dest=Path("results/scaling/weights.csv")
    temp=dest.with_suffix(".tmp")
    with temp.open("w") as out:
        writer=csv.DictWriter(out,fieldnames=rows[0],lineterminator="\n");writer.writeheader();writer.writerows(rows)
    temp.replace(dest)


if __name__=="__main__":
    main()
