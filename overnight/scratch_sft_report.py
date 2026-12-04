"""Regrade raw outputs against the original held-out requests and schemas."""
import csv
import json
from pathlib import Path

import jsonschema

from scratch_sft import DATA, OUTPUT, token_f1


def summarize(path, test):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    result = []
    for r in rows:
        gold = test[r["id"]]
        record = {"source": gold["source"], "truncated": r["truncated"]}
        if gold["source"] == "dolly":
            record["word_f1"] = token_f1(r["completion"], gold["answer"])
        else:
            try:
                call = json.loads(r["completion"])
            except (ValueError, RecursionError):
                call = None
            valid = isinstance(call, dict) and isinstance(call.get("name"), str) and isinstance(call.get("arguments"), dict)
            names = {tool["function"]["name"]:tool["function"]["parameters"] for tool in gold["tools"]}
            schema_ok = False
            if valid and call["name"] in names:
                try:
                    jsonschema.validate(call["arguments"], names[call["name"]])
                    schema_ok = True
                except jsonschema.ValidationError:
                    pass
            exact = json.dumps(call, sort_keys=True) == json.dumps(gold["answer"], sort_keys=True)
            record.update(json_call=int(valid), schema_ok=int(schema_ok), exact=int(exact),
                          correct_name=int(valid and call["name"] == gold["answer"]["name"]))
        result.append(record)
    by_src = []
    for src in ("dolly", "tools"):
        matching = [r for r in result if r["source"] == src]
        if matching:
            for metric in sorted(set(matching[0])-{"source"}):
                by_src.append(dict(file=path.name, source=src, metric=metric, n=len(matching),
                                   mean=sum(r[metric] for r in matching)/len(matching)))
    return by_src


def main():
    test = {r["id"]:r for s in (DATA/"test.jsonl").read_text().splitlines() if (r:=json.loads(s))}
    files = sorted(OUTPUT.glob("*-generation.jsonl")) + sorted(OUTPUT.glob("*-schema-*.jsonl"))
    rows = [row for path in files for row in summarize(path, test)]
    with (OUTPUT/"generation-metrics.csv").open("w") as out:
        writer = csv.DictWriter(out, fieldnames=["file","source","metric","n","mean"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
