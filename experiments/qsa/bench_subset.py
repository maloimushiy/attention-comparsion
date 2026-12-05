"""Time the MQAR QSA configuration and its two controls on one GPU."""
import argparse
import csv
from pathlib import Path

import torch

import bench


@torch.inference_mode()
def measure(output):
    methods = [("full",), ("dsa",), ("qsa", 4, 64)]
    fields = ("pass", "model", "context", "phase", "batch", "p50_ms", "p20_ms", "p80_ms")
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for repeat, order in enumerate((methods, methods[::-1])):
            for context in (1024, 2048, 10240):
                for method in order:
                    x = bench.make("mqar", 1, context, method)
                    cases = (("prefill", bench.prefill_fns(method, x)),
                             ("decode", bench.decode_fns(method, x, context)))
                    for phase, functions in cases:
                        p50, p20, p80 = bench.ms(functions["total"], graph=phase == "decode")
                        writer.writerow(dict(zip(fields, (repeat, bench.label(method), context,
                                                          phase, 1, p50, p20, p80))))
                    stream.flush()
                    print(repeat, context, bench.label(method), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    measure(parser.parse_args().output)
