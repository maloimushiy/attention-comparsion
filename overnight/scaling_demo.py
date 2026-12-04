"""Generate and score the fixed live-demo prompt with each SFT checkpoint on CUDA."""
import json
from pathlib import Path
from types import SimpleNamespace

from chat import generate

ROOT = Path("results/scaling/demo")
PROMPT = "Please look up the current weather in Bristol."
EXPECTED = {"name": "get_weather", "arguments": {"city": "Bristol"}}


def main():
    rows = []
    for scale in ("base", "300m"):
        for mode in ("full", "hybrid", "dsa"):
            path = Path(f"runs/overnight/scaling-sft/{mode}-{scale}/best.pt")
            text = generate(SimpleNamespace(
                arch="scratch", weights=path, device="cuda", max_new=96,
                tools=ROOT / "functions.json", prompt=PROMPT,
                tokenizer=Path("results/overnight/scratch/tokenizer.json"),
            ))
            try:
                call = json.loads(text)
            except json.JSONDecodeError:
                call = None
            rows.append(dict(mode=mode, scale=scale, checkpoint=str(path),
                             response=text, exact=call == EXPECTED))
    result = dict(prompt=PROMPT, expected=EXPECTED, generation="greedy, full prefix", responses=rows)
    (ROOT / "generations.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
