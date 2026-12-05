"""Run overnight/scratch_scaling.py on Windows, where `fcntl` does not exist.

The trainer uses fcntl only for an exclusive lock on its run folder; here the lock is a no-op,
so do not start two trainers on the same folder. Everything else runs unchanged. From the root:

    python experiments/attention_variants/train_27m.py full --scale base --microbatch 10 --checkpoint-from-length 10240 --steps 6400
"""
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

if torch.cuda.is_available():  # leave room for the display; an over-limit allocation raises in Python
    torch.cuda.set_per_process_memory_fraction(float(__import__("os").environ.get("GPU_FRACTION", "0.8")))
sys.argv = [str(ROOT / "overnight/scratch_scaling.py"), *sys.argv[1:]]
runpy.run_path(sys.argv[0], run_name="__main__")
