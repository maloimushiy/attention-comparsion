"""Run overnight/scratch_scaling.py on Windows, where `fcntl` does not exist.

The trainer uses fcntl only for an exclusive lock on its run folder; here the lock is a no-op,
so do not start two trainers on the same folder. Everything else runs unchanged. From the root:

    python experiments/issues_7_9/train_27m.py full --scale base --microbatch 10 --checkpoint-from-length 10240 --steps 6400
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
sys.argv = [str(ROOT / "overnight/scratch_scaling.py"), *sys.argv[1:]]
runpy.run_path(sys.argv[0], run_name="__main__")
