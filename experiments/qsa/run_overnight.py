"""Run a script from overnight/ on Windows: stub fcntl (used only for run-folder locks) and cap GPU memory.

    python experiments/qsa/run_overnight.py dsa_transfer.py --scale base --parent ... --microbatch 10
"""
import os
import runpy
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if "fcntl" not in sys.modules:
    try:
        import fcntl  # noqa: F401
    except ImportError:
        stub = types.ModuleType("fcntl")
        stub.LOCK_EX, stub.LOCK_NB, stub.LOCK_UN = 2, 4, 8
        stub.flock = lambda *args: None
        sys.modules["fcntl"] = stub
sys.path[:0] = [str(ROOT / "overnight"), str(ROOT)]
import torch  # noqa: E402

if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GPU_FRACTION", "0.8")))
script = ROOT / "overnight" / sys.argv[1]
sys.argv = [str(script), *sys.argv[2:]]
runpy.run_path(str(script), run_name="__main__")
